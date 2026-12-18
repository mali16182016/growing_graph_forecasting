from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy import sparse

from models.graph_updater import UPDATE_MODES
from models.htu_forecaster import HTUForecaster
from models.utility_transfer import GATE_TYPES
from trainers.utility_trainer import HTUTrainer, HTUTrainerConfig
from utils.device import list_gpus, select_device


BATCH_SIZE, LOOKBACK, HORIZON, NODE_COUNT = 4, 24, 6, 12


def synthetic_batch(seed: int = 7) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(BATCH_SIZE, LOOKBACK, NODE_COUNT, generator=generator)
    x_mask = (torch.rand(BATCH_SIZE, LOOKBACK, NODE_COUNT, generator=generator) > 0.2).float()
    node_active = torch.ones(BATCH_SIZE, NODE_COUNT, dtype=torch.bool)
    node_active[0, -3:] = False
    node_active[1, -2:] = False
    node_active[2, -1:] = False
    x_mask = x_mask * node_active.unsqueeze(1)
    x = torch.where(x_mask > 0, x, torch.zeros_like(x))
    y = torch.randn(BATCH_SIZE, HORIZON, NODE_COUNT, generator=generator)
    y_mask = (torch.rand(BATCH_SIZE, HORIZON, NODE_COUNT, generator=generator) > 0.15).float()
    y_mask = y_mask * node_active.unsqueeze(1)
    y = torch.where(y_mask > 0, y, torch.zeros_like(y))
    return {
        "x": x,
        "x_mask": x_mask,
        "y": y,
        "y_mask": y_mask,
        "node_active": node_active,
        "valid_history_len": x_mask.sum(dim=1) + torch.arange(NODE_COUNT).float(),
        "norm_mean": torch.zeros(BATCH_SIZE, NODE_COUNT),
        "norm_std": torch.ones(BATCH_SIZE, NODE_COUNT),
    }


def test_device_selection_uses_visible_indices_and_free_memory(monkeypatch, capsys) -> None:
    gib = 1024**3
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: f"Visible GPU {index}")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda index: ((2 + index) * gib, 4 * gib))
    devices = list_gpus()
    assert "[GPU 1] Visible GPU 1 | Free: 3.00 GB / Total: 4.00 GB" in capsys.readouterr().out
    assert str(select_device("auto", devices)) == "cuda:1"
    assert str(select_device("cuda:0", devices)) == "cuda:0"
    assert str(select_device("auto", [])) == "cpu"
    with pytest.raises(ValueError, match="sees 2"):
        select_device("cuda:2", devices)


def sparse_prior() -> sparse.csr_matrix:
    adjacency = np.zeros((NODE_COUNT, NODE_COUNT), dtype=np.float32)
    for i in range(NODE_COUNT):
        adjacency[i, (i - 1) % NODE_COUNT] = 1.0
        adjacency[i, (i + 1) % NODE_COUNT] = 1.0
    return sparse.csr_matrix(adjacency)


@pytest.mark.parametrize("prior", [None, "sparse"])
def test_shapes_and_forward_backward_with_or_without_prior(prior: str | None) -> None:
    torch.manual_seed(1)
    batch = synthetic_batch()
    model = HTUForecaster(
        LOOKBACK, HORIZON, hidden_dim=16, top_k=3, exploration_k=0
    )
    prediction, aux = model(
        batch, sparse_prior() if prior == "sparse" else None, return_aux=True
    )
    assert prediction.shape == (BATCH_SIZE, HORIZON, NODE_COUNT)
    assert aux["z"].shape == (BATCH_SIZE, NODE_COUNT, 16)
    assert aux["q"].shape == (BATCH_SIZE, NODE_COUNT, 4)
    assert aux["u_hat"].shape == (BATCH_SIZE, NODE_COUNT, NODE_COUNT)
    assert aux["adj_weights"].shape == (BATCH_SIZE, NODE_COUNT, NODE_COUNT)
    assert aux["cand_mask"].dtype == torch.bool
    assert torch.isfinite(prediction).all()
    prediction.square().mean().backward()
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_inactive_nodes_cannot_influence_active_predictions() -> None:
    torch.manual_seed(2)
    batch = synthetic_batch()
    model = HTUForecaster(
        LOOKBACK, HORIZON, hidden_dim=16, top_k=4, exploration_k=2
    ).eval()
    with torch.no_grad():
        reference = model(batch)
        modified = {key: value.clone() for key, value in batch.items()}
        inactive = ~batch["node_active"]
        # Deliberately violate both storage and mask conventions. Forecaster-level
        # isolation must still remove these nodes before M1 and candidate creation.
        modified["x"] = torch.where(
            inactive.unsqueeze(1), torch.full_like(batch["x"], 1.0e6), batch["x"]
        )
        modified["x_mask"] = torch.where(
            inactive.unsqueeze(1), torch.ones_like(batch["x_mask"]), batch["x_mask"]
        )
        changed = model(modified)
    active_output = batch["node_active"].unsqueeze(1).expand_as(reference)
    maximum_error = (reference - changed).abs()[active_output].max().item()
    assert maximum_error < 1.0e-6


def test_utility_relu_can_reject_every_external_edge() -> None:
    torch.manual_seed(3)
    batch = synthetic_batch()
    model = HTUForecaster(
        LOOKBACK,
        HORIZON,
        hidden_dim=16,
        top_k=3,
        exploration_k=0,
        delta=0.0,
        gate_type="utility_relu",
    ).eval()
    with torch.no_grad():
        for parameter in model.utility_transfer.utility_mlp.parameters():
            parameter.zero_()
        model.utility_transfer.utility_mlp[-1].bias.fill_(-1.0)
        prediction, aux = model(batch, return_aux=True)
        assert aux["cand_mask"].any()
        assert torch.all(aux["u_hat"][aux["cand_mask"]] <= model.utility_transfer.delta)
        assert torch.count_nonzero(aux["adj_weights"]) == 0
        local_only = model.predict_from_features(
            aux["z"], aux["q"], torch.zeros_like(aux["adj_weights"]), aux["base_pred"]
        )
    torch.testing.assert_close(prediction, local_only, atol=0.0, rtol=0.0)
    torch.testing.assert_close(prediction, aux["base_pred"], atol=0.0, rtol=0.0)


def test_scaled_gate_and_window_specific_counterfactual_path() -> None:
    torch.manual_seed(15)
    batch = synthetic_batch()
    model = HTUForecaster(LOOKBACK, HORIZON, hidden_dim=8, top_k=3, exploration_k=0, dropout=0.3)
    with torch.no_grad():
        model.utility_transfer.utility_mlp[-1].bias.fill_(0.001)
        prediction, aux = model(batch, return_aux=True)
        scale = model.utility_transfer.raw_scale.exp()
        torch.testing.assert_close(scale, torch.tensor(15.0))
        torch.testing.assert_close(aux["u_hat"][aux["cand_mask"]], torch.full_like(
            aux["u_hat"][aux["cand_mask"]], 0.001,
        ))
        positive = 0.015 * aux["cand_mask"].float()
        expected = positive / (1.0 + positive.sum(dim=-1, keepdim=True))
        torch.testing.assert_close(aux["adj_weights"], expected)
        windows = torch.tensor([2, 0])
        replayed = model.predict_from_features(
            aux["z"][windows], aux["q"][windows], aux["adj_weights"][windows], aux["base_pred"][windows],
        )
        torch.testing.assert_close(replayed, prediction[windows])
        receivers = torch.tensor([1, 3])
        local_replay = model.predict_from_features(
            aux["z"][windows], aux["q"][windows], aux["adj_weights"][windows, receivers],
            aux["base_pred"][windows, :, receivers].unsqueeze(-1), receiver_idx=receivers,
        )
        torch.testing.assert_close(local_replay.squeeze(-1), prediction[windows, :, receivers])
    total, _ = HTUTrainer(model).compute_losses(batch)
    total.backward()
    scale_gradient = model.utility_transfer.raw_scale.grad
    assert scale_gradient is not None and scale_gradient.abs().item() > 0


@pytest.mark.parametrize("loss_type", ["huber", "ranking"])
def test_counterfactual_utility_supervision_has_finite_gradient(loss_type: str) -> None:
    torch.manual_seed(11)
    batch = synthetic_batch(seed=13)
    model = HTUForecaster(
        LOOKBACK, HORIZON, hidden_dim=16, top_k=4, exploration_k=1
    )
    trainer = HTUTrainer(
        model,
        config=HTUTrainerConfig(
            utility_loss_type=loss_type,
            max_counterfactual_edges=8,
            utility_loss_weight=1.0,
        ),
    )
    model.zero_grad(set_to_none=True)
    _, details = trainer.compute_losses(batch)
    utility_loss = details["utility_loss"]
    assert torch.isfinite(utility_loss)
    assert details["counterfactual_count"].item() > 0
    assert details["counterfactual_delete_count"].item() > 0
    assert details["counterfactual_add_count"].item() > 0
    utility_loss.backward()
    gradients = [
        parameter.grad
        for parameter in model.utility_transfer.utility_mlp.parameters()
        if parameter.grad is not None
    ]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    assert sum(float(gradient.abs().sum()) for gradient in gradients) > 0.0


@pytest.mark.parametrize("gate_type", GATE_TYPES)
@pytest.mark.parametrize("update_mode", UPDATE_MODES)
def test_all_gate_and_update_ablation_switches_run(
    gate_type: str, update_mode: str
) -> None:
    torch.manual_seed(19)
    batch = synthetic_batch() | {
        key: value[:2] for key, value in synthetic_batch().items()
    }
    model = HTUForecaster(
        LOOKBACK,
        HORIZON,
        hidden_dim=8,
        top_k=2,
        exploration_k=0,
        gate_type=gate_type,
        update_mode=update_mode,
    ).eval()
    prior = sparse_prior() if update_mode == "fixed_prior" else None
    prediction, aux = model(batch, prior, return_aux=True)
    assert prediction.shape == (2, HORIZON, NODE_COUNT)
    assert torch.isfinite(prediction).all()
    assert torch.isfinite(aux["adj_weights"]).all()
