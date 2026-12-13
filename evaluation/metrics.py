from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable

import numpy as np
import torch


def _masked_error(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    *,
    squared: bool,
) -> torch.Tensor:
    if prediction.shape != target.shape or prediction.shape != mask.shape:
        raise ValueError("prediction, target, and mask must have identical shapes")
    valid = mask > 0
    error = prediction - target
    error = error.square() if squared else error.abs()
    numerator = torch.where(valid, error, torch.zeros_like(error)).sum()
    denominator = valid.sum().clamp_min(1).to(dtype=error.dtype)
    return numerator / denominator


def masked_mae(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    return _masked_error(prediction, target, mask, squared=False)


def masked_mse(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    return _masked_error(prediction, target, mask, squared=True)


class MaskedMetricAccumulator:
    """Streaming normalized/physical metrics by group and horizon segment."""

    def __init__(
        self,
        mean: np.ndarray | torch.Tensor,
        std: np.ndarray | torch.Tensor,
        history_groups: Iterable[str],
        horizon: int,
    ) -> None:
        self.mean = torch.as_tensor(mean, dtype=torch.float32)
        self.std = torch.as_tensor(std, dtype=torch.float32)
        self.history_groups = np.asarray(list(history_groups), dtype=str)
        self.horizon = int(horizon)
        if self.mean.shape != self.std.shape or self.mean.ndim != 1:
            raise ValueError("mean/std must be aligned (N,) vectors")
        if self.history_groups.shape != (self.mean.numel(),):
            raise ValueError("history_groups must have length N")
        third = max(1, self.horizon // 3)
        self.segment_slices = {
            "all": slice(0, self.horizon),
            "short": slice(0, third),
            "long": slice(self.horizon - third, self.horizon),
        }
        self.node_selectors = {
            "overall": np.ones(self.mean.numel(), dtype=bool),
            "early": self.history_groups == "early",
            "mid": self.history_groups == "mid",
            "late": self.history_groups == "late",
        }
        self._sums: dict[tuple[str, str, str], list[float]] = defaultdict(
            lambda: [0.0, 0.0, 0.0]
        )

    @torch.no_grad()
    def update(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
    ) -> None:
        if prediction.shape != target.shape or prediction.shape != mask.shape:
            raise ValueError("prediction, target, and mask must share shape (B, H, N)")
        if prediction.ndim != 3 or prediction.shape[1:] != (
            self.horizon,
            self.mean.numel(),
        ):
            raise ValueError("Expected prediction shape (B, H, N)")
        normalized_error = prediction - target
        std = self.std.to(device=prediction.device).view(1, 1, -1)
        errors = {
            "normalized": normalized_error,
            "physical": normalized_error * std,
        }
        valid_mask = mask > 0
        for scale, error in errors.items():
            for group, selector_np in self.node_selectors.items():
                selector = torch.as_tensor(selector_np, device=prediction.device).view(1, 1, -1)
                for segment, step_slice in self.segment_slices.items():
                    selected_mask = valid_mask[:, step_slice, :] & selector
                    selected_error = error[:, step_slice, :]
                    absolute_sum = torch.where(
                        selected_mask,
                        selected_error.abs(),
                        torch.zeros_like(selected_error),
                    ).sum(dtype=torch.float64)
                    squared_sum = torch.where(
                        selected_mask,
                        selected_error.square(),
                        torch.zeros_like(selected_error),
                    ).sum(dtype=torch.float64)
                    count = selected_mask.sum(dtype=torch.float64)
                    totals = self._sums[(scale, group, segment)]
                    totals[0] += float(absolute_sum.cpu())
                    totals[1] += float(squared_sum.cpu())
                    totals[2] += float(count.cpu())

    def compute(self) -> dict[str, object]:
        output: dict[str, object] = {"normalized": {}, "physical": {}}
        for scale in ("normalized", "physical"):
            scale_result: dict[str, object] = {}
            for group in ("overall", "early", "mid", "late"):
                group_result: dict[str, object] = {}
                for segment in ("all", "short", "long"):
                    absolute_sum, squared_sum, count = self._sums[(scale, group, segment)]
                    denominator = max(count, 1.0)
                    group_result[segment] = {
                        "mae": absolute_sum / denominator,
                        "rmse": math.sqrt(squared_sum / denominator),
                        "count": int(count),
                    }
                scale_result[group] = group_result
            output[scale] = scale_result

        gaps: dict[str, object] = {}
        for scale in ("normalized", "physical"):
            scale_gaps: dict[str, object] = {}
            scale_result = output[scale]
            assert isinstance(scale_result, dict)
            for segment in ("all", "short", "long"):
                early = scale_result["early"][segment]
                late = scale_result["late"][segment]
                scale_gaps[segment] = {
                    "mae": late["mae"] - early["mae"],
                    "rmse": late["rmse"] - early["rmse"],
                }
            gaps[scale] = scale_gaps
        output["late_minus_early"] = gaps
        return output
