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


def _format_std(
    std: torch.Tensor | np.ndarray,
    batch_size: int,
    node_count: int,
    device: torch.device,
) -> torch.Tensor:
    t = torch.as_tensor(std, dtype=torch.float32, device=device)
    if t.ndim == 1 and t.shape == (node_count,):
        return t.view(1, 1, node_count)
    if t.ndim == 2 and t.shape == (batch_size, node_count):
        return t.view(batch_size, 1, node_count)
    raise ValueError(f"Expected std shape ({node_count},) or ({batch_size}, {node_count}), got {tuple(t.shape)}")


def _format_old_mask(
    old_node_mask: torch.Tensor | np.ndarray,
    batch_size: int,
    node_count: int,
    device: torch.device,
) -> torch.Tensor:
    m = torch.as_tensor(old_node_mask, dtype=torch.bool, device=device)
    if m.ndim == 1 and m.shape == (node_count,):
        return m.view(1, 1, node_count)
    if m.ndim == 2 and m.shape == (batch_size, node_count):
        return m.view(batch_size, 1, node_count)
    raise ValueError(
        f"Expected old_node_mask shape ({node_count},) or ({batch_size}, {node_count}), got {tuple(m.shape)}"
    )


@torch.no_grad()
def compute_d_old(
    pred_full: torch.Tensor,
    pred_old_only: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    old_node_mask: torch.Tensor | np.ndarray,
    *,
    std: torch.Tensor | np.ndarray | None = None,
) -> dict[str, float]:
    """Compute structural degradation D_old = R_old(G_t; theta) - R_old(G_t^{-Delta V_t}; theta).

    Positive values indicate degradation on existing nodes after new nodes join;
    negative values indicate positive reverse transfer from incoming nodes.
    """
    if not (pred_full.shape == pred_old_only.shape == target.shape == mask.shape):
        raise ValueError("pred_full, pred_old_only, target, and mask must share shape (B, H, N)")
    if pred_full.ndim != 3:
        raise ValueError("Expected tensors of shape (B, H, N)")

    batch_size, _, node_count = pred_full.shape
    old_sel = _format_old_mask(old_node_mask, batch_size, node_count, pred_full.device)
    valid = (mask > 0) & old_sel
    count = float(valid.sum(dtype=torch.float64).cpu())
    denom = max(count, 1.0)

    def _pair_metrics(err_full: torch.Tensor, err_old: torch.Tensor) -> dict[str, float]:
        mae_full = float(torch.where(valid, err_full.abs(), torch.zeros_like(err_full)).sum(dtype=torch.float64).cpu()) / denom
        mae_old = float(torch.where(valid, err_old.abs(), torch.zeros_like(err_old)).sum(dtype=torch.float64).cpu()) / denom
        rmse_full = math.sqrt(
            float(torch.where(valid, err_full.square(), torch.zeros_like(err_full)).sum(dtype=torch.float64).cpu()) / denom
        )
        rmse_old = math.sqrt(
            float(torch.where(valid, err_old.square(), torch.zeros_like(err_old)).sum(dtype=torch.float64).cpu()) / denom
        )
        return {
            "d_old_mae": mae_full - mae_old,
            "d_old_rmse": rmse_full - rmse_old,
            "full_mae": mae_full,
            "old_only_mae": mae_old,
            "full_rmse": rmse_full,
            "old_only_rmse": rmse_old,
            "count": int(count),
        }

    norm_err_full = pred_full - target
    norm_err_old = pred_old_only - target
    result = _pair_metrics(norm_err_full, norm_err_old)

    if std is not None:
        scale = _format_std(std, batch_size, node_count, pred_full.device)
        phys = _pair_metrics(norm_err_full * scale, norm_err_old * scale)
        result["physical_d_old_mae"] = phys["d_old_mae"]
        result["physical_d_old_rmse"] = phys["d_old_rmse"]
    return result


class StructuralDegradationAccumulator:
    """Streaming accumulator for D_old across multiple batches."""

    def __init__(self, default_std: np.ndarray | torch.Tensor | None = None) -> None:
        self.default_std = (
            torch.as_tensor(default_std, dtype=torch.float32) if default_std is not None else None
        )
        self._sums: dict[str, list[float]] = {
            "normalized": [0.0, 0.0, 0.0, 0.0, 0.0],  # abs_f, sq_f, abs_o, sq_o, count
            "physical": [0.0, 0.0, 0.0, 0.0, 0.0],
        }

    @torch.no_grad()
    def update(
        self,
        pred_full: torch.Tensor,
        pred_old_only: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        old_node_mask: torch.Tensor | np.ndarray,
        *,
        std: torch.Tensor | np.ndarray | None = None,
    ) -> None:
        if not (pred_full.shape == pred_old_only.shape == target.shape == mask.shape):
            raise ValueError("pred_full, pred_old_only, target, and mask must share shape (B, H, N)")
        batch_size, _, node_count = pred_full.shape
        old_sel = _format_old_mask(old_node_mask, batch_size, node_count, pred_full.device)
        valid = (mask > 0) & old_sel
        count = float(valid.sum(dtype=torch.float64).cpu())
        if count == 0.0:
            return

        err_f = pred_full - target
        err_o = pred_old_only - target
        pairs = [("normalized", err_f, err_o)]

        active_std = std if std is not None else self.default_std
        if active_std is not None:
            scale = _format_std(active_std, batch_size, node_count, pred_full.device)
            pairs.append(("physical", err_f * scale, err_o * scale))

        for name, ef, eo in pairs:
            buf = self._sums[name]
            buf[0] += float(torch.where(valid, ef.abs(), torch.zeros_like(ef)).sum(dtype=torch.float64).cpu())
            buf[1] += float(torch.where(valid, ef.square(), torch.zeros_like(ef)).sum(dtype=torch.float64).cpu())
            buf[2] += float(torch.where(valid, eo.abs(), torch.zeros_like(eo)).sum(dtype=torch.float64).cpu())
            buf[3] += float(torch.where(valid, eo.square(), torch.zeros_like(eo)).sum(dtype=torch.float64).cpu())
            buf[4] += count

    def compute(self) -> dict[str, dict[str, float]]:
        output: dict[str, dict[str, float]] = {}
        for name, (abs_f, sq_f, abs_o, sq_o, count) in self._sums.items():
            if count == 0.0 and name == "physical":
                continue
            denom = max(count, 1.0)
            mae_f, mae_o = abs_f / denom, abs_o / denom
            rmse_f, rmse_o = math.sqrt(sq_f / denom), math.sqrt(sq_o / denom)
            output[name] = {
                "d_old_mae": mae_f - mae_o,
                "d_old_rmse": rmse_f - rmse_o,
                "full_mae": mae_f,
                "old_only_mae": mae_o,
                "full_rmse": rmse_f,
                "old_only_rmse": rmse_o,
                "count": int(count),
            }
        return output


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
        *,
        std: torch.Tensor | np.ndarray | None = None,
    ) -> None:
        if prediction.shape != target.shape or prediction.shape != mask.shape:
            raise ValueError("prediction, target, and mask must share shape (B, H, N)")
        if prediction.ndim != 3 or prediction.shape[1:] != (
            self.horizon,
            self.mean.numel(),
        ):
            raise ValueError("Expected prediction shape (B, H, N)")
        normalized_error = prediction - target
        active_std = (
            _format_std(std, prediction.shape[0], self.mean.numel(), prediction.device)
            if std is not None
            else self.std.to(device=prediction.device).view(1, 1, -1)
        )
        errors = {
            "normalized": normalized_error,
            "physical": normalized_error * active_std,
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