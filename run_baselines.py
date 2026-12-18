from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from data.dataset import DATASET_NAMES, GrowingGraphDataset, GrowingGraphStore
from evaluation.metrics import MaskedMetricAccumulator, masked_mae
from models.baselines import (
    ChannelIndependentLinear,
    ChannelIndependentNLinear,
    LastValidBaseline,
)


DEFAULT_PROCESSED_ROOT = Path(__file__).resolve().parents[1] / "growing_graph_preprocessing" / "processed"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def deterministic_subset(dataset: Dataset[Any], maximum: int | None) -> Dataset[Any]:
    if maximum is None or maximum <= 0 or len(dataset) <= maximum:
        return dataset
    indices = np.linspace(0, len(dataset) - 1, maximum, dtype=np.int64)
    indices = np.unique(indices).tolist()
    return Subset(dataset, indices)


def make_loader(
    dataset: Dataset[Any],
    batch_size: int,
    *,
    shuffle: bool,
    seed: int,
) -> DataLoader[Any]:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=False,
        generator=generator,
    )


def forward_model(
    model: torch.nn.Module,
    x: torch.Tensor,
    x_mask: torch.Tensor,
) -> torch.Tensor:
    if isinstance(model, (LastValidBaseline, ChannelIndependentNLinear)):
        return model(x, x_mask)
    return model(x)


@torch.no_grad()
def validation_loss(
    model: torch.nn.Module,
    loader: DataLoader[Any],
    device: torch.device,
) -> float:
    model.eval()
    numerator = 0.0
    denominator = 0
    for batch in loader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        y_mask = batch["y_mask"].to(device)
        prediction = forward_model(model, x, batch["x_mask"].to(device))
        valid = y_mask > 0
        numerator += float(
            torch.where(valid, (prediction - y).abs(), torch.zeros_like(prediction)).sum().cpu()
        )
        denominator += int(valid.sum().cpu())
    return numerator / max(denominator, 1)


def train_linear(
    model: torch.nn.Module,
    train_loader: DataLoader[Any],
    val_loader: DataLoader[Any],
    *,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    patience: int,
) -> dict[str, Any]:
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    best_state = copy.deepcopy(model.state_dict())
    best_val = validation_loss(model, val_loader, device)
    initial_val = best_val
    print(f"    epoch=0 initial_val_mae={initial_val:.6f}", flush=True)
    stale_epochs = 0
    history: list[dict[str, float | int]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        batch_count = 0
        for batch in train_loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            y_mask = batch["y_mask"].to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = forward_model(model, x, batch["x_mask"].to(device))
            loss = masked_mae(prediction, y, y_mask)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach().cpu())
            batch_count += 1
        val_mae = validation_loss(model, val_loader, device)
        train_mae = loss_sum / max(batch_count, 1)
        history.append({"epoch": epoch, "train_mae": train_mae, "val_mae": val_mae})
        print(f"    epoch={epoch} train_mae={train_mae:.6f} val_mae={val_mae:.6f}", flush=True)
        if val_mae < best_val - 1e-8:
            best_val = val_mae
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break
    model.load_state_dict(best_state)
    return {
        "initial_val_mae": initial_val,
        "best_val_mae": best_val,
        "epochs_ran": len(history),
        "history": history,
    }


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    model_name: str,
    loader: DataLoader[Any],
    store: GrowingGraphStore,
    device: torch.device,
) -> dict[str, object]:
    model.to(device)
    model.eval()
    accumulator = MaskedMetricAccumulator(
        store.mean, store.std, store.history_groups, store.horizon
    )
    for batch in loader:
        x = batch["x"].to(device)
        prediction = forward_model(model, x, batch["x_mask"].to(device))
        accumulator.update(
            prediction,
            batch["y"].to(device),
            batch["y_mask"].to(device),
        )
    return accumulator.compute()


def metric_cell(metrics: dict[str, Any], scale: str, group: str, metric: str) -> float:
    return float(metrics[scale][group]["all"][metric])


def markdown_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" if index < 2 else "---:" for index in range(len(headers))) + "|",
        *["| " + " | ".join(row) + " |" for row in rows],
    ]


def write_markdown(
    path: Path,
    records: list[dict[str, Any]],
    args: argparse.Namespace,
) -> None:
    if args.max_train_anchors <= 0 and args.max_val_anchors <= 0:
        fitting_note = (
            "All train, validation, and test anchors are used. Model selection uses validation metrics only."
        )
    else:
        fitting_note = (
            "All test anchors are evaluated. The parameterized pilot uses a deterministic, evenly spaced "
            "subset of training/validation anchors to keep the CPU check lightweight; actual counts are "
            "reported below."
        )
    lines = [
        "# Lightweight baseline summary",
        "",
        fitting_note,
        "",
    ]
    group_headers = [
        "Dataset", "Model", "Overall MAE", "Overall RMSE", "Early MAE", "Early RMSE",
        "Mid MAE", "Mid RMSE", "Late MAE", "Late RMSE", "Late-Early MAE gap",
        "Late-Early RMSE gap",
    ]
    for scale in ("normalized", "physical"):
        rows: list[list[str]] = []
        for record in records:
            metrics = record["metrics"]
            gap = metrics["late_minus_early"][scale]["all"]
            row = [record["dataset"], record["model"]]
            for group in ("overall", "early", "mid", "late"):
                row.extend(
                    [
                        f"{metric_cell(metrics, scale, group, 'mae'):.6f}",
                        f"{metric_cell(metrics, scale, group, 'rmse'):.6f}",
                    ]
                )
            row.extend([f"{gap['mae']:.6f}", f"{gap['rmse']:.6f}"])
            rows.append(row)
        lines.extend([f"## {scale.title()} scale", ""])
        lines.extend(markdown_table(group_headers, rows))
        lines.append("")

    horizon_headers = [
        "Dataset", "Model", "Norm short MAE", "Norm long MAE", "Physical short MAE",
        "Physical long MAE",
    ]
    horizon_rows: list[list[str]] = []
    for record in records:
        metrics = record["metrics"]
        horizon_rows.append(
            [
                record["dataset"],
                record["model"],
                f"{metrics['normalized']['overall']['short']['mae']:.6f}",
                f"{metrics['normalized']['overall']['long']['mae']:.6f}",
                f"{metrics['physical']['overall']['short']['mae']:.6f}",
                f"{metrics['physical']['overall']['long']['mae']:.6f}",
            ]
        )
    lines.extend(["## Horizon decay (overall)", ""])
    lines.extend(markdown_table(horizon_headers, horizon_rows))
    lines.extend(["", "## Linear pilot fitting", ""])
    fitting_rows: list[list[str]] = []
    for record in records:
        if record["model"] == "LastValidBaseline":
            continue
        training = record["training"]
        fitting_rows.append(
            [
                record["dataset"],
                str(training["train_anchors_used"]),
                str(training["train_anchors_available"]),
                str(training["val_anchors_used"]),
                str(training["epochs_ran"]),
                f"{training['best_val_mae']:.6f}",
            ]
        )
    lines.extend(
        markdown_table(
            ["Dataset", "Train used", "Train available", "Val used", "Epochs", "Best val MAE"],
            fitting_rows,
        )
    )
    lines.extend(
        [
            "",
            f"Configuration: batch size `{args.batch_size}`, max train anchors `{args.max_train_anchors}`, "
            f"max validation anchors `{args.max_val_anchors}`, learning rate `{args.learning_rate}`, "
            f"seed `{args.seed}`.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run two lightweight growing-graph baselines.")
    parser.add_argument("--processed-root", type=Path, default=DEFAULT_PROCESSED_ROOT)
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--datasets", nargs="+", choices=DATASET_NAMES, default=list(DATASET_NAMES))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-train-anchors", type=int, default=1024)
    parser.add_argument("--max-val-anchors", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    set_seed(args.seed)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.results_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    for dataset_name in args.datasets:
        started = time.perf_counter()
        print(f"[{dataset_name}] loading read-only arrays", flush=True)
        store = GrowingGraphStore(args.processed_root, dataset_name)
        train_dataset = GrowingGraphDataset(split="train", store=store)
        val_dataset = GrowingGraphDataset(split="val", store=store)
        test_dataset = GrowingGraphDataset(split="test", store=store)
        test_loader = make_loader(test_dataset, args.batch_size, shuffle=False, seed=args.seed)

        print(f"[{dataset_name}] evaluating LastValidBaseline", flush=True)
        last_valid = LastValidBaseline(store.horizon)
        last_metrics = evaluate_model(last_valid, "LastValidBaseline", test_loader, store, device)
        records.append(
            {
                "dataset": dataset_name,
                "model": "LastValidBaseline",
                "metrics": last_metrics,
                "training": {"parameter_free": True},
            }
        )

        train_subset = deterministic_subset(train_dataset, args.max_train_anchors)
        val_subset = deterministic_subset(val_dataset, args.max_val_anchors)
        train_loader = make_loader(train_subset, args.batch_size, shuffle=True, seed=args.seed)
        val_loader = make_loader(val_subset, args.batch_size, shuffle=False, seed=args.seed)
        parameterized_models = (
            ("ChannelIndependentLinear", ChannelIndependentLinear(store.lookback, store.horizon)),
            ("ChannelIndependentNLinear", ChannelIndependentNLinear(store.lookback, store.horizon)),
        )
        for model_name, model in parameterized_models:
            print(
                f"[{dataset_name}] training {model_name} "
                f"({len(train_subset)}/{len(train_dataset)} train anchors)",
                flush=True,
            )
            training = train_linear(
                model,
                train_loader,
                val_loader,
                device=device,
                epochs=args.epochs,
                learning_rate=args.learning_rate,
                weight_decay=args.weight_decay,
                patience=args.patience,
            )
            training.update(
                {
                    "train_anchors_used": len(train_subset),
                    "train_anchors_available": len(train_dataset),
                    "val_anchors_used": len(val_subset),
                    "val_anchors_available": len(val_dataset),
                }
            )
            checkpoint_name = model_name.replace("ChannelIndependent", "channel_").lower()
            torch.save(model.state_dict(), checkpoint_dir / f"{dataset_name}_{checkpoint_name}.pt")
            print(f"[{dataset_name}] evaluating {model_name}", flush=True)
            model_metrics = evaluate_model(model, model_name, test_loader, store, device)
            records.append(
                {
                    "dataset": dataset_name,
                    "model": model_name,
                    "metrics": model_metrics,
                    "training": training,
                }
            )
        print(f"[{dataset_name}] finished in {time.perf_counter() - started:.1f}s", flush=True)

    payload = {
        "processed_root": str(args.processed_root.resolve()),
        "device": str(device),
        "seed": args.seed,
        "records": records,
    }
    (args.results_dir / "baseline_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_markdown(args.results_dir / "baseline_summary.md", records, args)
    print(f"Wrote {args.results_dir / 'baseline_summary.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
