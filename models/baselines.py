from __future__ import annotations

import torch
from torch import nn


def last_valid_value(x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
    """Return (B, N) last-valid values, or zero for an all-missing window."""
    if x.shape != x_mask.shape or x.ndim != 3:
        raise ValueError("x and x_mask must share shape (B, L, N)")
    valid = x_mask > 0
    reversed_valid = valid.flip(dims=(1,))
    has_valid = valid.any(dim=1)
    reversed_offset = reversed_valid.to(torch.int64).argmax(dim=1)
    last_index = x.shape[1] - 1 - reversed_offset
    last_value = torch.gather(x, 1, last_index.unsqueeze(1)).squeeze(1)
    return torch.where(has_valid, last_value, torch.zeros_like(last_value))


class LastValidBaseline(nn.Module):
    """Repeat each node's last observed normalized value for all future steps."""

    def __init__(self, horizon: int) -> None:
        super().__init__()
        self.horizon = int(horizon)

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        last_value = last_valid_value(x, x_mask)
        return last_value.unsqueeze(1).expand(-1, self.horizon, -1)


class ChannelIndependentLinear(nn.Module):
    """One shared L->H linear map applied independently to every node."""

    def __init__(self, lookback: int, horizon: int) -> None:
        super().__init__()
        self.lookback = int(lookback)
        self.horizon = int(horizon)
        self.projection = nn.Linear(self.lookback, self.horizon)
        # Persistence initialization makes the first optimization step stable.
        with torch.no_grad():
            self.projection.weight.zero_()
            self.projection.weight[:, -1] = 1.0
            self.projection.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] != self.lookback:
            raise ValueError(f"Expected x shape (B, {self.lookback}, N)")
        return self.projection(x.transpose(1, 2)).transpose(1, 2)


class ChannelIndependentNLinear(nn.Module):
    """Predict residual changes relative to each node's last valid value.

    Missing history positions stay zero in residual space, preventing a missing
    storage zero from becoming a spurious ``-x_last`` signal.
    """

    def __init__(self, lookback: int, horizon: int) -> None:
        super().__init__()
        self.lookback = int(lookback)
        self.horizon = int(horizon)
        self.residual_projection = nn.Linear(self.lookback, self.horizon)
        # Zero residual initially reproduces LastValidBaseline exactly.
        with torch.no_grad():
            self.residual_projection.weight.zero_()
            self.residual_projection.bias.zero_()

    def forward(self, x: torch.Tensor, x_mask: torch.Tensor) -> torch.Tensor:
        if x.shape != x_mask.shape or x.ndim != 3 or x.shape[1] != self.lookback:
            raise ValueError(f"Expected x/x_mask shape (B, {self.lookback}, N)")
        last_value = last_valid_value(x, x_mask)
        residual = torch.where(
            x_mask > 0,
            x - last_value.unsqueeze(1),
            torch.zeros_like(x),
        )
        predicted_residual = self.residual_projection(residual.transpose(1, 2)).transpose(1, 2)
        return predicted_residual + last_value.unsqueeze(1)
