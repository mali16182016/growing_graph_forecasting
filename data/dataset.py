from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Literal

import numpy as np
import pandas as pd
import torch
from scipy import sparse
from torch.utils.data import Dataset


DATASET_NAMES = (
    "hzmb",
    "evoxxltraffic",
    "london_smart_meters",
    "uci_electricity",
    "usgs_nhdplus",
)
Split = Literal["train", "val", "test"]
Protocol = Literal["final_graph", "growth_stage"]


class GrowingGraphStore:
    """Read-only, shared backing store for one processed dataset."""

    def __init__(self, processed_root: str | Path, dataset_name: str) -> None:
        if dataset_name not in DATASET_NAMES:
            raise ValueError(f"Unknown dataset {dataset_name!r}; expected one of {DATASET_NAMES}")
        self.dataset_name = dataset_name
        self.dataset_dir = Path(processed_root) / dataset_name
        if not self.dataset_dir.is_dir():
            raise FileNotFoundError(self.dataset_dir)

        self.values = np.load(
            self.dataset_dir / "values.npy", mmap_mode="r", allow_pickle=False
        )
        self.mask = np.load(
            self.dataset_dir / "mask.npy", mmap_mode="r", allow_pickle=False
        )
        self.timestamps = np.load(
            self.dataset_dir / "timestamps.npy", mmap_mode="r", allow_pickle=False
        )
        self.summary = json.loads(
            (self.dataset_dir / "dataset_summary.json").read_text(encoding="utf-8")
        )
        self.node_meta = pd.read_csv(
            self.dataset_dir / "node_meta.csv", dtype={"node_id": str}
        )
        with np.load(self.dataset_dir / "scaler.npz", allow_pickle=False) as scaler:
            self.mean = np.asarray(scaler["mean"], dtype=np.float32)
            self.std = np.asarray(scaler["std"], dtype=np.float32)

        if self.values.shape != self.mask.shape:
            raise ValueError("values.npy and mask.npy must have identical shapes")
        self.total_steps, self.node_count = self.values.shape
        if (self.total_steps, self.node_count) != (
            int(self.summary["T"]),
            int(self.summary["N"]),
        ):
            raise ValueError("Array shape does not match dataset_summary.json")
        if self.mean.shape != (self.node_count,) or self.std.shape != (self.node_count,):
            raise ValueError("Per-node scaler arrays must have shape (N,)")
        if not np.isfinite(self.mean).all() or not np.isfinite(self.std).all():
            raise ValueError("Scaler contains NaN/Inf")
        if np.any(self.std <= 0):
            raise ValueError("Scaler std must be positive")
        if len(self.node_meta) != self.node_count:
            raise ValueError("node_meta.csv row count must equal N")

        self.arrival_idx = self.node_meta["arrival_idx"].to_numpy(dtype=np.int64)
        self.history_groups = self.node_meta["history_group"].astype(str).to_numpy()
        if set(self.history_groups) != {"early", "mid", "late"}:
            raise ValueError("history_group must contain early/mid/late")

        # Prefix[t, i] is exactly mask[:t, i].sum(); uint32 is ample for all T here.
        self.valid_prefix = np.empty(
            (self.total_steps + 1, self.node_count), dtype=np.uint32
        )
        self.valid_prefix[0] = 0
        np.cumsum(self.mask, axis=0, dtype=np.uint32, out=self.valid_prefix[1:])

        # Lazy prefix sums for O(N) leakage-safe dynamic normalization in Growth-stage.
        self._value_prefix: np.ndarray | None = None
        self._sq_value_prefix: np.ndarray | None = None

    @property
    def lookback(self) -> int:
        return int(self.summary["lookback"])

    @property
    def horizon(self) -> int:
        return int(self.summary["horizon"])

    def ensure_dynamic_stats(self) -> None:
        """Precompute float64 masked prefix sums once for fast leakage-safe dynamic z-score."""
        if self._value_prefix is not None and self._sq_value_prefix is not None:
            return
        vals = np.asarray(self.values, dtype=np.float64)
        msk = np.asarray(self.mask, dtype=np.float64)
        masked_vals = np.where(msk > 0, vals, 0.0)

        self._value_prefix = np.empty((self.total_steps + 1, self.node_count), dtype=np.float64)
        self._value_prefix[0] = 0.0
        np.cumsum(masked_vals, axis=0, out=self._value_prefix[1:])

        self._sq_value_prefix = np.empty((self.total_steps + 1, self.node_count), dtype=np.float64)
        self._sq_value_prefix[0] = 0.0
        np.cumsum(masked_vals * masked_vals, axis=0, out=self._sq_value_prefix[1:])

    def dynamic_scaler_at(self, anchor: int) -> tuple[np.ndarray, np.ndarray]:
        """Compute per-node (mean, std) strictly from valid observations in [0, anchor)."""
        self.ensure_dynamic_stats()
        assert self._value_prefix is not None and self._sq_value_prefix is not None
        counts = self.valid_prefix[anchor].astype(np.float64)
        valid = counts > 0
        means = np.zeros(self.node_count, dtype=np.float64)
        stds = np.ones(self.node_count, dtype=np.float64)
        if np.any(valid):
            s1 = self._value_prefix[anchor, valid]
            s2 = self._sq_value_prefix[anchor, valid]
            c = counts[valid]
            m = s1 / c
            var = np.maximum(s2 / c - m * m, 0.0)
            sd = np.sqrt(var)
            sd = np.where(np.isfinite(sd) & (sd >= 1e-8), sd, 1.0)
            means[valid] = m
            stds[valid] = sd
        return means.astype(np.float32), stds.astype(np.float32)

    def load_prior_adj(self) -> sparse.csr_matrix | None:
        """Load the optional prior without mutating the frozen source directory."""
        prior_info = self.summary["prior_adj"]
        if not bool(prior_info["available"]):
            return None
        prior = sparse.load_npz(self.dataset_dir / "prior_adj.npz").tocsr()
        if prior.shape != (self.node_count, self.node_count):
            raise ValueError("prior_adj.npz must have shape (N, N)")
        return prior


def _resolve_holdout_mask(
    node_count: int, holdout_nodes: Iterable[int] | np.ndarray | None
) -> np.ndarray:
    mask = np.zeros(node_count, dtype=bool)
    if holdout_nodes is None:
        return mask
    arr = np.asarray(list(holdout_nodes)) if not isinstance(holdout_nodes, np.ndarray) else holdout_nodes
    if arr.dtype == bool:
        if arr.shape != (node_count,):
            raise ValueError(f"Boolean holdout_nodes must have shape ({node_count},)")
        return arr.copy()
    indices = arr.astype(np.int64)
    if np.any((indices < 0) | (indices >= node_count)):
        raise ValueError("holdout_nodes indices out of bounds")
    mask[indices] = True
    return mask


class GrowingGraphDataset(Dataset[dict[str, torch.Tensor]]):
    """Leakage-safe sliding windows over a :class:`GrowingGraphStore`.

    Supports both ``final_graph`` (static train-only scaler) and ``growth_stage``
    (per-anchor dynamic scaler strictly using ``[0, anchor)``), plus optional
    ``holdout_nodes`` masking during training for inductive evaluation.
    """

    def __init__(
        self,
        processed_root: str | Path | None = None,
        dataset_name: str | None = None,
        split: Split = "train",
        *,
        store: GrowingGraphStore | None = None,
        anchor_stride: int = 1,
        protocol: Protocol = "final_graph",
        dynamic_norm: bool | None = None,
        stage_bounds: tuple[int, int] | None = None,
        holdout_nodes: Iterable[int] | np.ndarray | None = None,
    ) -> None:
        if store is None:
            if processed_root is None or dataset_name is None:
                raise ValueError("Provide store or both processed_root and dataset_name")
            store = GrowingGraphStore(processed_root, dataset_name)
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val, or test")
        if protocol not in {"final_graph", "growth_stage"}:
            raise ValueError("protocol must be final_graph or growth_stage")
        if anchor_stride <= 0:
            raise ValueError("anchor_stride must be positive")

        self.store = store
        self.split = split
        self.protocol = protocol
        self.anchor_stride = int(anchor_stride)
        # Default: dynamic normalization is enabled automatically in growth_stage.
        self.dynamic_norm = (protocol == "growth_stage") if dynamic_norm is None else bool(dynamic_norm)
        if self.dynamic_norm:
            self.store.ensure_dynamic_stats()

        self.holdout_mask = _resolve_holdout_mask(store.node_count, holdout_nodes)
        self._mask_holdout_now = (self.split == "train") and bool(self.holdout_mask.any())

        if stage_bounds is not None:
            start, end = int(stage_bounds[0]), int(stage_bounds[1])
            start = max(start, self.store.lookback)
            end = min(end, self.store.total_steps - self.store.horizon)
        else:
            start, end = self.anchor_bounds(split)

        if end < start:
            raise ValueError(
                f"Empty {split} anchor range for {store.dataset_name}: [{start}, {end}]"
            )
        self.anchors = np.arange(start, end + 1, anchor_stride, dtype=np.int64)

    def anchor_bounds(self, split: Split | None = None) -> tuple[int, int]:
        split = split or self.split
        summary = self.store.summary
        lookback = self.store.lookback
        horizon = self.store.horizon
        splits = summary["splits"]
        if split == "train":
            return lookback, int(splits["train_end"]) - horizon
        if split == "val":
            return int(splits.get("val_start", splits["train_end"])), int(splits["val_end"]) - horizon
        return int(splits["test_start"]), int(splits["test_end"]) - horizon

    def window_bounds(self, index: int) -> tuple[int, int, int, int]:
        anchor = int(self.anchors[index])
        return (
            anchor - self.store.lookback,
            anchor,
            anchor,
            anchor + self.store.horizon,
        )

    def __len__(self) -> int:
        return int(self.anchors.size)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        anchor = int(self.anchors[index])
        x_start = anchor - self.store.lookback
        y_end = anchor + self.store.horizon

        x_mask = np.asarray(self.store.mask[x_start:anchor], dtype=np.float32).copy()
        y_mask = np.asarray(self.store.mask[anchor:y_end], dtype=np.float32).copy()
        x_raw = np.asarray(self.store.values[x_start:anchor], dtype=np.float32)
        y_raw = np.asarray(self.store.values[anchor:y_end], dtype=np.float32)

        if self.dynamic_norm:
            norm_mean, norm_std = self.store.dynamic_scaler_at(anchor)
        else:
            norm_mean, norm_std = self.store.mean, self.store.std

        x = ((x_raw - norm_mean) / norm_std).astype(np.float32)
        y = ((y_raw - norm_mean) / norm_std).astype(np.float32)

        node_active = (self.store.arrival_idx < anchor).copy()
        valid_history_len = self.store.valid_prefix[anchor].astype(np.float32, copy=True)

        # Inductive isolation: completely hide holdout nodes during training.
        if self._mask_holdout_now:
            x_mask[:, self.holdout_mask] = 0.0
            y_mask[:, self.holdout_mask] = 0.0
            node_active[self.holdout_mask] = False
            valid_history_len[self.holdout_mask] = 0.0

        x[x_mask == 0] = 0.0
        y[y_mask == 0] = 0.0

        return {
            "x": torch.from_numpy(np.ascontiguousarray(x)),
            "x_mask": torch.from_numpy(np.ascontiguousarray(x_mask)),
            "y": torch.from_numpy(np.ascontiguousarray(y)),
            "y_mask": torch.from_numpy(np.ascontiguousarray(y_mask)),
            "node_active": torch.from_numpy(node_active),
            "valid_history_len": torch.from_numpy(valid_history_len),
            "norm_mean": torch.from_numpy(norm_mean.copy()),
            "norm_std": torch.from_numpy(norm_std.copy()),
            "holdout_mask": torch.from_numpy(self.holdout_mask.copy()),
            "anchor": torch.tensor(anchor, dtype=torch.int64),
        }
