from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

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

    @property
    def lookback(self) -> int:
        return int(self.summary["lookback"])

    @property
    def horizon(self) -> int:
        return int(self.summary["horizon"])

    def load_prior_adj(self) -> sparse.csr_matrix | None:
        """Load the optional prior without mutating the frozen source directory."""
        prior_info = self.summary["prior_adj"]
        if not bool(prior_info["available"]):
            return None
        prior = sparse.load_npz(self.dataset_dir / "prior_adj.npz").tocsr()
        if prior.shape != (self.node_count, self.node_count):
            raise ValueError("prior_adj.npz must have shape (N, N)")
        return prior


class GrowingGraphDataset(Dataset[dict[str, torch.Tensor]]):
    """Leakage-safe sliding windows over a :class:`GrowingGraphStore`."""

    def __init__(
        self,
        processed_root: str | Path | None = None,
        dataset_name: str | None = None,
        split: Split = "train",
        *,
        store: GrowingGraphStore | None = None,
        anchor_stride: int = 1,
    ) -> None:
        if store is None:
            if processed_root is None or dataset_name is None:
                raise ValueError("Provide store or both processed_root and dataset_name")
            store = GrowingGraphStore(processed_root, dataset_name)
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val, or test")
        if anchor_stride <= 0:
            raise ValueError("anchor_stride must be positive")
        self.store = store
        self.split = split
        self.anchor_stride = int(anchor_stride)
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
            return int(splits["train_end"]), int(splits["val_end"]) - horizon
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
        x = ((x_raw - self.store.mean) / self.store.std).astype(np.float32)
        y = ((y_raw - self.store.mean) / self.store.std).astype(np.float32)
        x[x_mask == 0] = 0.0
        y[y_mask == 0] = 0.0

        node_active = (self.store.arrival_idx < anchor)
        valid_history_len = self.store.valid_prefix[anchor].astype(np.float32, copy=True)
        return {
            "x": torch.from_numpy(np.ascontiguousarray(x)),
            "x_mask": torch.from_numpy(np.ascontiguousarray(x_mask)),
            "y": torch.from_numpy(np.ascontiguousarray(y)),
            "y_mask": torch.from_numpy(np.ascontiguousarray(y_mask)),
            "node_active": torch.from_numpy(node_active.copy()),
            "valid_history_len": torch.from_numpy(valid_history_len),
            "anchor": torch.tensor(anchor, dtype=torch.int64),
        }
