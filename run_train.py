from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.dataset import DATASET_NAMES, GrowingGraphDataset, GrowingGraphStore
from evaluation.metrics import MaskedMetricAccumulator, masked_mae
from models.baselines import ChannelIndependentNLinear
from models.htu_forecaster import HTUForecaster
from models.utility_transfer import GateType
from trainers.utility_trainer import (
    UTILITY_MOMENT_NAMES, HTUTrainer, HTUTrainerConfig, UtilityLossType, utility_correlation,
)
from utils.device import list_gpus, select_device


DEFAULT_PROCESSED_ROOT = Path(__file__).resolve().parents[1] / "growing_graph_preprocessing" / "processed"
MODEL_NAMES = ("nlinear", "softmax_attn", "htu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        key: value.to(device, non_blocking=device.type == "cuda")
        for key, value in batch.items()
    }


def forward_model(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    prior_adj: torch.Tensor | None,
) -> torch.Tensor:
    """Unified forward adapter for NLinear and HTUForecaster."""
    if isinstance(model, HTUForecaster):
        return model(batch, prior_adj=prior_adj)
    return model(batch["x"], batch["x_mask"])


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    store: GrowingGraphStore,
    prior_adj: torch.Tensor | None,
    device: torch.device,
    *,
    graph_diagnostics: bool = False,
) -> dict[str, Any]:
    model.eval()
    acc = MaskedMetricAccumulator(
        mean=store.mean,
        std=store.std,
        history_groups=store.history_groups,
        horizon=store.horizon,
    )
    graph_totals = torch.zeros(4, device=device, dtype=torch.float64)
    for raw_batch in loader:
        batch = move_batch(raw_batch, device)
        if graph_diagnostics and isinstance(model, HTUForecaster):
            pred, aux = model(batch, prior_adj=prior_adj, return_aux=True)
            graph_totals += torch.stack((
                aux["adj_weights"].sum(),
                batch["node_active"].sum(),
                (aux["adj_weights"] > 0).sum(),
                aux["cand_mask"].sum(),
            ))
        else:
            pred = forward_model(model, batch, prior_adj)
        acc.update(pred, batch["y"], batch["y_mask"], std=batch["norm_std"])
    metrics = acc.compute()
    if graph_diagnostics and isinstance(model, HTUForecaster):
        total_weight, active, accepted, candidates = graph_totals.cpu().tolist()
        metrics["graph_diagnostics"] = {
            "avg_in_weight": total_weight / max(active, 1),
            "active_edge_ratio": accepted / max(candidates, 1),
        }
    return metrics


def train_standard(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    store: GrowingGraphStore,
    prior_adj: torch.Tensor | None,
    device: torch.device,
    epochs: int,
    lr: float,
    patience: int,
) -> tuple[torch.nn.Module, float]:
    """Standard masked-MAE training loop for NLinear and Softmax Attention."""
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val = evaluate(model, val_loader, store, prior_adj, device)["normalized"]["overall"]["all"]["mae"]
    best_state = copy.deepcopy(model.state_dict())
    bad_epochs = 0

    for epoch in range(1, epochs + 1):
        model.train()
        losses: list[float] = []
        for raw_batch in train_loader:
            batch = move_batch(raw_batch, device)
            optimizer.zero_grad()
            pred = forward_model(model, batch, prior_adj)
            loss = masked_mae(pred, batch["y"], batch["y_mask"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        val_mae = evaluate(model, val_loader, store, prior_adj, device)["normalized"]["overall"]["all"]["mae"]
        print(f"  [Epoch {epoch:02d}/{epochs}] train_mae={np.mean(losses):.5f} | val_mae={val_mae:.5f}")
        if val_mae < best_val - 1e-6:
            best_val = val_mae
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"  Early stopping at epoch {epoch} (best val_mae={best_val:.5f})")
                break

    model.load_state_dict(best_state)
    return model, best_val


def train_htu(
    model: HTUForecaster,
    train_loader: DataLoader,
    val_loader: DataLoader,
    store: GrowingGraphStore,
    prior_adj: torch.Tensor | None,
    device: torch.device,
    epochs: int,
    lr: float,
    patience: int,
    utility_loss_type: UtilityLossType,
    lambda_u: float,
) -> tuple[HTUForecaster, dict[str, Any]]:
    """Train utility against empirical add/delete edge interventions."""
    model.to(device)
    gate_scale = model.utility_transfer.raw_scale
    optimizer = torch.optim.AdamW(
        [
            {"params": [parameter for parameter in model.parameters() if parameter is not gate_scale]},
            {"params": [gate_scale], "lr": 10 * lr, "weight_decay": 0.0},
        ],
        lr=lr,
        weight_decay=1e-4,
    )
    trainer = HTUTrainer(
        model,
        optimizer=optimizer,
        config=HTUTrainerConfig(utility_loss_type=utility_loss_type, utility_loss_weight=lambda_u),
    )
    print(f"  Counterfactual supervision: {trainer.config.utility_loss_type}, weight={lambda_u:g}")

    best_val = evaluate(model, val_loader, store, prior_adj, device)["normalized"]["overall"]["all"]["mae"]
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    bad_epochs = 0
    history = []
    for epoch in range(1, epochs + 1):
        steps = [trainer.train_step(move_batch(batch, device), prior_adj=prior_adj) for batch in train_loader]
        val_mae = evaluate(model, val_loader, store, prior_adj, device)["normalized"]["overall"]["all"]["mae"]
        active = sum(step["active_node_count"] for step in steps)
        candidates = sum(step["candidate_count"] for step in steps)
        moments = [sum(step[name] for step in steps) for name in UTILITY_MOMENT_NAMES]
        record = {
            "epoch": epoch,
            "loss": float(np.mean([step["loss"] for step in steps])),
            "utility_loss": float(np.mean([step["utility_loss"] for step in steps])),
            "avg_in_weight": sum(step["avg_in_weight"] * step["active_node_count"] for step in steps) / max(active, 1),
            "active_edge_ratio": sum(step["active_edge_ratio"] * step["candidate_count"] for step in steps) / max(candidates, 1),
            "utility_corr": utility_correlation(moments),
            "counterfactual_edges": int(moments[0]),
            "gate_scale": float(gate_scale.detach().exp().item()),
            "val_mae": val_mae,
        }
        history.append(record)
        print(
            f"  [Epoch {epoch:02d}/{epochs}] loss={record['loss']:.5f} | "
            f"utility_loss={record['utility_loss']:.5f} | avg_in_weight={record['avg_in_weight']:.4f} | "
            f"active_edge_ratio={record['active_edge_ratio']:.4f} | utility_corr={record['utility_corr']:+.4f} | "
            f"val_mae={val_mae:.5f}",
            flush=True,
        )
        if val_mae < best_val - 1e-6:
            best_val = val_mae
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"  Early stopping at epoch {epoch} (best val_mae={best_val:.5f})")
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        validation_moments = torch.zeros(len(UTILITY_MOMENT_NAMES), device=device, dtype=torch.float64)
        for raw_batch in val_loader:
            _, diagnostics = trainer.compute_losses(
                move_batch(raw_batch, device), prior_adj, counterfactual_budget=128,
            )
            validation_moments += diagnostics["utility_moments"]
        validation_stats = validation_moments.cpu().tolist()
    validation_corr = utility_correlation(validation_stats)
    print(
        f"  [Selected epoch {best_epoch:02d}] val_utility_corr={validation_corr:+.4f} "
        f"on {int(validation_stats[0])} counterfactual edges",
        flush=True,
    )
    return model, {
        "best_val_mae": best_val,
        "selected_epoch": best_epoch,
        "utility_loss_type": utility_loss_type,
        "validation_utility_corr": validation_corr,
        "validation_counterfactual_edges": int(validation_stats[0]),
        "epochs": history,
    }


def build_htu_model(store: GrowingGraphStore, gate_type: GateType, d_model: int) -> HTUForecaster:
    return HTUForecaster(store.lookback, store.horizon, hidden_dim=d_model, gate_type=gate_type)


def format_summary_table(results: dict[str, dict[str, Any]], scale: str = "normalized") -> str:
    header = (
        f"## {scale.capitalize()} scale (Test Split)\n\n"
        "| Model | Overall MAE | Overall RMSE | Early MAE | Mid MAE | Late MAE | Late-Early MAE gap |\n"
        "|---|---:|---:|---:|---:|---:|---:|\n"
    )
    rows = []
    for name, metrics in results.items():
        m = metrics[scale]
        gap = metrics["late_minus_early"][scale]["all"]["mae"]
        rows.append(
            f"| {name} | {m['overall']['all']['mae']:.6f} | {m['overall']['all']['rmse']:.6f} | "
            f"{m['early']['all']['mae']:.6f} | {m['mid']['all']['mae']:.6f} | "
            f"{m['late']['all']['mae']:.6f} | {gap:+.6f} |"
        )
    return header + "\n".join(rows) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Pilot comparison: NLinear vs Softmax Attention vs HTU")
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--dataset", choices=DATASET_NAMES, default="hzmb")
    parser.add_argument("--protocol", default="final_graph", choices=("final_graph", "growth_stage"))
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--utility-loss", type=str, default="huber", choices=["huber", "ranking"])
    parser.add_argument("--lambda-u", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:<visible index>")
    parser.add_argument("--list-gpus", action="store_true", help="List visible CUDA GPUs and exit")
    parser.add_argument("--num-workers", type=int, default=-1, help="-1 selects 0 on Windows and 2 on Linux")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    devices = list_gpus()
    if args.list_gpus:
        return
    try:
        device = select_device(args.device, devices)
    except ValueError as error:
        parser.error(str(error))
    if args.num_workers < -1:
        parser.error("--num-workers must be -1 or nonnegative")
    workers = (0 if os.name == "nt" else 2) if args.num_workers == -1 else args.num_workers
    output_dir = args.output_dir or Path("results") / f"{args.dataset}_{args.protocol}"
    print(f"Running on {device}, workers={workers}, dataset={args.dataset}, protocol={args.protocol}")

    store = GrowingGraphStore(args.processed_root, args.dataset)
    prior_sparse = store.load_prior_adj()
    prior_adj = (
        torch.from_numpy(prior_sparse.toarray()).to(device=device, dtype=torch.float32)
        if prior_sparse is not None
        else None
    )

    train_ds = GrowingGraphDataset(store=store, split="train", protocol=args.protocol)
    val_ds = GrowingGraphDataset(store=store, split="val", protocol=args.protocol)
    test_ds = GrowingGraphDataset(store=store, split="test", protocol=args.protocol)

    loader_options = {
        "batch_size": args.batch_size,
        "num_workers": workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": workers > 0,
    }
    train_loader = DataLoader(train_ds, shuffle=True, **loader_options)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_options)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_options)

    output_dir.mkdir(parents=True, exist_ok=True)
    all_results: dict[str, dict[str, Any]] = {}
    for model_key in args.models:
        set_seed(args.seed)
        print(f"\n=== Training {model_key} ===")
        if model_key == "htu":
            model = build_htu_model(store, gate_type="utility_relu", d_model=args.d_model)
            model, training = train_htu(
                model, train_loader, val_loader, store, prior_adj, device,
                args.epochs, args.lr, args.patience, args.utility_loss, args.lambda_u,
            )
        else:
            model = (
                ChannelIndependentNLinear(lookback=store.lookback, horizon=store.horizon)
                if model_key == "nlinear"
                else build_htu_model(store, gate_type="softmax_attn", d_model=args.d_model)
            )
            model, best_val = train_standard(
                model, train_loader, val_loader, store, prior_adj, device, args.epochs, args.lr, args.patience,
            )
            training = {"best_val_mae": best_val}

        test_metrics = evaluate(model, test_loader, store, prior_adj, device, graph_diagnostics=model_key == "htu")
        all_results[model_key] = test_metrics
        settings = {
            "model": model_key,
            "dataset": args.dataset,
            "protocol": args.protocol,
            "seed": args.seed,
            "processed_root": str(args.processed_root.resolve()),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "patience": args.patience,
            "d_model": args.d_model,
            "utility_loss": args.utility_loss if model_key == "htu" else None,
            "lambda_u": args.lambda_u if model_key == "htu" else None,
        }
        fingerprint = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:10]
        tag = f"_{args.utility_loss}" if model_key == "htu" else ""
        name = f"{args.dataset}_{model_key}_{args.protocol}_seed{args.seed}{tag}_{fingerprint}"
        report = format_summary_table({model_key: test_metrics}, "normalized")
        report += "\n" + format_summary_table({model_key: test_metrics}, "physical")
        if model_key == "htu":
            selected_epoch = training["selected_epoch"]
            graph = test_metrics["graph_diagnostics"]
            report += (
                f"\nSelected epoch: {selected_epoch}\n\n"
                f"- Test avg_in_weight: {graph['avg_in_weight']:.4f}\n"
                f"- Test active_edge_ratio: {graph['active_edge_ratio']:.4f}\n"
                f"- Validation utility_corr for the selected model: {training['validation_utility_corr']:+.4f}\n"
            )
            if selected_epoch:
                selected = training["epochs"][selected_epoch - 1]
                report += f"- Training utility_corr at selected epoch: {selected['utility_corr']:+.4f}\n"
        (output_dir / f"{name}_summary.md").write_text(report, encoding="utf-8")
        (output_dir / f"{name}_metrics.json").write_text(
            json.dumps({
                "settings": {**settings, "device": str(device), "num_workers": workers},
                "training": training,
                "test": test_metrics,
            }, indent=2, allow_nan=False), encoding="utf-8",
        )

    print("\n" + format_summary_table(all_results, "normalized"))
    print(format_summary_table(all_results, "physical"))
    print(f"Saved results to {output_dir}")


if __name__ == "__main__":
    main()
