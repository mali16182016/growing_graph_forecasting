from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from data.dataset import DATASET_NAMES, GrowingGraphDataset, GrowingGraphStore
from evaluation.metrics import MaskedMetricAccumulator, masked_mae, masked_mse
from models.baselines import ChannelIndependentNLinear, LastValidBaseline


PROCESSED_ROOT = Path(
    r"E:\Projects_Python\immersed_tunnel\growing_graph_preprocessing\processed"
)


@pytest.mark.parametrize("dataset_name", DATASET_NAMES)
def test_window_boundaries_and_no_future_leakage(dataset_name: str) -> None:
    store = GrowingGraphStore(PROCESSED_ROOT, dataset_name)
    splits = store.summary["splits"]
    expected = {
        "train": (store.lookback, int(splits["train_end"]) - store.horizon),
        "val": (int(splits.get("val_start", splits["train_end"])), int(splits["val_end"]) - store.horizon),
        "test": (int(splits["test_start"]), int(splits["test_end"]) - store.horizon),
    }
    for split, (first, last) in expected.items():
        dataset = GrowingGraphDataset(split=split, store=store)
        assert int(dataset.anchors[0]) == first
        assert int(dataset.anchors[-1]) == last
        x_start, x_end, y_start, y_end = dataset.window_bounds(0)
        assert (x_start, x_end, y_start, y_end) == (
            first - store.lookback,
            first,
            first,
            first + store.horizon,
        )
        last_bounds = dataset.window_bounds(len(dataset) - 1)
        if split == "train":
            assert last_bounds[3] <= int(splits["train_end"])
        elif split == "val":
            assert last_bounds[2] >= int(splits.get("val_start", splits["train_end"]))
            assert last_bounds[3] <= int(splits["val_end"])
        else:
            assert last_bounds[2] >= int(splits["test_start"])
            assert last_bounds[3] <= int(splits["test_end"])


@pytest.mark.parametrize("dataset_name", DATASET_NAMES)
def test_masked_values_remain_zero_and_history_prefix_is_exact(dataset_name: str) -> None:
    store = GrowingGraphStore(PROCESSED_ROOT, dataset_name)
    for split in ("train", "val", "test"):
        dataset = GrowingGraphDataset(split=split, store=store)
        indices = sorted({0, len(dataset) // 2, len(dataset) - 1})
        for index in indices:
            sample = dataset[index]
            assert torch.all(sample["x"][sample["x_mask"] == 0] == 0.0)
            assert torch.all(sample["y"][sample["y_mask"] == 0] == 0.0)
            anchor = int(sample["anchor"])
            expected = np.asarray(store.mask[:anchor]).sum(axis=0, dtype=np.int64)
            np.testing.assert_array_equal(
                sample["valid_history_len"].numpy(), expected.astype(np.float32)
            )
            np.testing.assert_array_equal(
                sample["node_active"].numpy(), store.arrival_idx < anchor
            )


def test_masked_losses_and_metrics_are_exact_with_many_missing_targets() -> None:
    prediction = torch.tensor(
        [[[1.0, 99.0, 99.0], [99.0, 99.0, 99.0], [99.0, 99.0, 3.0]]]
    )
    target = torch.zeros_like(prediction)
    mask = torch.tensor(
        [[[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]]
    )
    assert torch.isclose(masked_mae(prediction, target, mask), torch.tensor(2.0))
    assert torch.isclose(masked_mse(prediction, target, mask), torch.tensor(5.0))
    empty_mask = torch.zeros_like(mask)
    assert torch.isfinite(masked_mae(prediction, target, empty_mask))
    assert masked_mae(prediction, target, empty_mask).item() == 0.0

    accumulator = MaskedMetricAccumulator(
        mean=np.zeros(3, dtype=np.float32),
        std=np.array([2.0, 5.0, 10.0], dtype=np.float32),
        history_groups=np.array(["early", "mid", "late"]),
        horizon=3,
    )
    accumulator.update(prediction, target, mask)
    metrics = accumulator.compute()
    assert metrics["normalized"]["overall"]["all"]["mae"] == pytest.approx(2.0)
    assert metrics["normalized"]["overall"]["all"]["rmse"] == pytest.approx(np.sqrt(5.0))
    assert metrics["physical"]["overall"]["all"]["mae"] == pytest.approx(16.0)
    assert metrics["physical"]["overall"]["all"]["rmse"] == pytest.approx(np.sqrt(452.0))
    assert metrics["late_minus_early"]["normalized"]["all"]["mae"] == pytest.approx(2.0)


def test_nlinear_zero_residual_initialization_matches_last_valid() -> None:
    x = torch.tensor(
        [
            [
                [1.0, 0.0, 0.0],
                [2.0, 4.0, 0.0],
                [0.0, 5.0, 0.0],
                [3.0, 0.0, 0.0],
            ]
        ]
    )
    x_mask = torch.tensor(
        [
            [
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
            ]
        ]
    )
    persistence = LastValidBaseline(horizon=3)(x, x_mask)
    nlinear = ChannelIndependentNLinear(lookback=4, horizon=3)(x, x_mask)
    torch.testing.assert_close(nlinear, persistence)
    torch.testing.assert_close(persistence[0, 0], torch.tensor([3.0, 5.0, 0.0]))
