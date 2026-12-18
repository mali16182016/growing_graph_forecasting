from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class HeterogeneousHistoryEncoder(nn.Module):
    """Shared, mask-aware encoder for heterogeneous node histories.

    The encoder never mixes nodes. Cross-node information is introduced only by
    :class:`TransferUtilityLayer`, which makes inactive-node isolation explicit.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        *,
        history_budget: float = 10_000.0,
        kernels: tuple[int, ...] = (3, 5, 9),
        recent_fraction: float = 0.25,
        use_sufficiency: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        if history_budget <= 0:
            raise ValueError("history_budget must be positive")
        if not kernels or any(k <= 0 or k % 2 == 0 for k in kernels):
            raise ValueError("kernels must be a non-empty tuple of positive odd integers")
        if not 0 < recent_fraction <= 1:
            raise ValueError("recent_fraction must be in (0, 1]")

        self.hidden_dim = int(hidden_dim)
        self.history_budget = float(history_budget)
        self.recent_fraction = float(recent_fraction)
        self.use_sufficiency = bool(use_sufficiency)

        self.temporal_convs = nn.ModuleList(
            nn.Conv1d(2, self.hidden_dim, kernel_size=k, padding=k // 2)
            for k in kernels
        )
        # Four local statistics complement the multi-scale convolutional pools:
        # masked mean/std, last valid value, and an endpoint trend estimate.
        feature_dim = len(kernels) * self.hidden_dim + 4 + 4
        self.fusion = nn.Sequential(
            nn.Linear(feature_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.norm = nn.LayerNorm(self.hidden_dim)

    @staticmethod
    def _last_valid(x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        valid = mask > 0
        has_valid = valid.any(dim=1)
        reverse_offset = valid.flip(dims=(1,)).to(torch.int64).argmax(dim=1)
        last_index = x.shape[1] - 1 - reverse_offset
        last = torch.gather(x, 1, last_index.unsqueeze(1)).squeeze(1)
        return torch.where(has_valid, last, torch.zeros_like(last)), last_index

    def _sufficiency(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        valid_history_len: torch.Tensor,
    ) -> torch.Tensor:
        """Return q=(amount, completeness, recency, predictability)."""
        batch_size, lookback, node_count = x.shape
        valid = mask > 0
        dtype = x.dtype

        amount = torch.log1p(valid_history_len.clamp_min(0).to(dtype))
        amount = (amount / math.log1p(self.history_budget)).clamp(0.0, 1.0)

        full_rate = valid.to(dtype).mean(dim=1)
        recent_steps = max(1, int(math.ceil(lookback * self.recent_fraction)))
        recent_rate = valid[:, -recent_steps:].to(dtype).mean(dim=1)
        # One descriptor deliberately carries both global and recent completeness.
        completeness = 0.5 * (full_rate + recent_rate)

        _, last_index = self._last_valid(x, mask)
        has_valid = valid.any(dim=1)
        distance = (lookback - 1 - last_index).to(dtype)
        recency_scale = max(float(recent_steps), 1.0)
        recency = torch.exp(-distance / recency_scale)
        recency = torch.where(has_valid, recency, torch.zeros_like(recency))

        consecutive = valid[:, 1:] & valid[:, :-1]
        absolute_diff = (x[:, 1:] - x[:, :-1]).abs()
        pair_count = consecutive.sum(dim=1)
        mean_diff = torch.where(
            pair_count > 0,
            (absolute_diff * consecutive.to(dtype)).sum(dim=1)
            / pair_count.clamp_min(1).to(dtype),
            torch.zeros(batch_size, node_count, dtype=dtype, device=x.device),
        )
        obs_count = valid.sum(dim=1)
        mean_level = (x.abs() * valid.to(dtype)).sum(dim=1) / obs_count.clamp_min(1).to(dtype)
        predictability = torch.exp(-mean_diff / (mean_level + 1.0e-4))
        predictability = torch.where(
            pair_count > 0, predictability, torch.zeros_like(predictability)
        )

        q = torch.stack((amount, completeness, recency, predictability), dim=-1)
        if not self.use_sufficiency:
            q = torch.zeros_like(q)
        return q

    def forward(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor,
        valid_history_len: torch.Tensor,
        node_active: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3 or x.shape != x_mask.shape:
            raise ValueError("x and x_mask must share shape (B, L, N)")
        if valid_history_len.shape != (x.shape[0], x.shape[2]):
            raise ValueError("valid_history_len must have shape (B, N)")

        mask = (x_mask > 0).to(dtype=x.dtype)
        if node_active is not None:
            if node_active.shape != (x.shape[0], x.shape[2]):
                raise ValueError("node_active must have shape (B, N)")
            active = node_active.to(torch.bool)
            mask = mask * active.unsqueeze(1).to(x.dtype)
            valid_history_len = torch.where(
                active, valid_history_len, torch.zeros_like(valid_history_len)
            )
        else:
            active = torch.ones(
                x.shape[0], x.shape[2], dtype=torch.bool, device=x.device
            )

        masked_x = torch.where(mask > 0, x, torch.zeros_like(x))
        batch_size, lookback, node_count = x.shape
        conv_input = torch.stack((masked_x, mask), dim=2)
        conv_input = conv_input.permute(0, 3, 2, 1).reshape(batch_size * node_count, 2, lookback)
        flat_mask = mask.permute(0, 2, 1).reshape(batch_size * node_count, 1, lookback)
        denominator = flat_mask.sum(dim=-1).clamp_min(1.0)

        pooled = []
        for convolution in self.temporal_convs:
            temporal = F.gelu(convolution(conv_input))
            pooled.append((temporal * flat_mask).sum(dim=-1) / denominator)

        count = mask.sum(dim=1).clamp_min(1.0)
        mean = (masked_x * mask).sum(dim=1) / count
        variance = ((masked_x - mean.unsqueeze(1)).square() * mask).sum(dim=1) / count
        std = variance.clamp_min(0.0).sqrt()
        last, last_index = self._last_valid(masked_x, mask)
        first_index = (mask > 0).to(torch.int64).argmax(dim=1)
        first = torch.gather(masked_x, 1, first_index.unsqueeze(1)).squeeze(1)
        span = (last_index - first_index).clamp_min(1).to(x.dtype)
        trend = (last - first) / span

        q = self._sufficiency(masked_x, mask, valid_history_len)
        statistics = torch.stack((mean, std, last, trend), dim=-1)
        temporal_features = torch.cat(pooled, dim=-1).reshape(batch_size, node_count, -1)
        fused = torch.cat((temporal_features, statistics, q), dim=-1)
        z = self.norm(self.fusion(fused))
        z = z * active.unsqueeze(-1).to(z.dtype)
        q = q * active.unsqueeze(-1).to(q.dtype)
        return z, q
