from __future__ import annotations

import torch
from torch import nn

from .encoder import HeterogeneousHistoryEncoder
from .graph_updater import GrowingGraphUpdater, UpdateMode
from .utility_transfer import GateType, TransferUtilityLayer


class HTUForecaster(nn.Module):
    """History-Conditioned Transfer Utility forecaster (M1--M4)."""

    def __init__(
        self,
        lookback: int,
        horizon: int,
        *,
        hidden_dim: int = 64,
        history_budget: float = 10_000.0,
        top_k: int = 8,
        exploration_k: int = 1,
        delta: float = 0.0,
        eta: float = 1.0,
        gate_type: GateType = "utility_relu",
        update_mode: UpdateMode = "selective_incremental",
        use_sufficiency: bool = True,
        use_last_value_anchor: bool = True,
        use_local_linear_skip: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if lookback <= 0 or horizon <= 0:
            raise ValueError("lookback and horizon must be positive")
        self.lookback = int(lookback)
        self.horizon = int(horizon)
        self.hidden_dim = int(hidden_dim)
        self.use_last_value_anchor = bool(use_last_value_anchor)
        self.use_local_linear_skip = bool(use_local_linear_skip)

        self.encoder = HeterogeneousHistoryEncoder(
            hidden_dim,
            history_budget=history_budget,
            use_sufficiency=use_sufficiency,
            dropout=dropout,
        )
        self.graph_updater = GrowingGraphUpdater(
            top_k=top_k,
            exploration_k=exploration_k,
            update_mode=update_mode,
        )
        self.utility_transfer = TransferUtilityLayer(
            hidden_dim,
            delta=delta,
            eta=eta,
            gate_type=gate_type,
            dropout=dropout,
        )
        self.prediction_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Identity(),
            nn.Linear(hidden_dim, horizon),
        )
        if self.use_local_linear_skip:
            # Shared-parameter channel-independent linear skip preserving local periodicity.
            self.local_linear = nn.Linear(lookback, horizon)
            nn.init.zeros_(self.local_linear.weight)
            nn.init.zeros_(self.local_linear.bias)
            # Small residual scale so training starts near local baseline and learns transfer corrections.
            self.residual_scale = nn.Parameter(torch.tensor(0.1))
        else:
            self.local_linear = None
            self.residual_scale = None

    @staticmethod
    def _extract_last_valid(
        safe_x: torch.Tensor,
        safe_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return the last valid observation per (batch, node) with shape (B, 1, N)."""
        time_idx = torch.arange(safe_x.shape[1], device=safe_x.device).view(1, -1, 1)
        masked_idx = torch.where(safe_mask, time_idx, torch.full_like(time_idx, -1))
        last_idx = masked_idx.argmax(dim=1, keepdim=True)
        has_valid = safe_mask.any(dim=1, keepdim=True)
        last_valid = torch.gather(safe_x, dim=1, index=last_idx)
        return torch.where(has_valid, last_valid, torch.zeros_like(last_valid))

    def _predict_head(self, node_features: torch.Tensor) -> torch.Tensor:
        delta = self.prediction_head(node_features).transpose(1, 2)
        if self.residual_scale is not None:
            delta = self.residual_scale * delta
        return delta

    def predict_from_features(
        self,
        z: torch.Tensor,
        q: torch.Tensor,
        adj_weights: torch.Tensor,
        base_pred: torch.Tensor,
        *,
        receiver_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Re-run only transfer aggregation and M4 for edge counterfactuals."""
        if q.shape != (*z.shape[:2], 4):
            raise ValueError("q must have shape (B, N, 4)")
        n_receivers = z.shape[1] if receiver_idx is None else 1
        if base_pred.shape != (z.shape[0], self.horizon, n_receivers):
            raise ValueError("base_pred must have shape (B, H, N) for the same windows")
        transferred = self.utility_transfer.aggregate_from_weights(z, adj_weights, receiver_idx=receiver_idx)
        local = z if receiver_idx is None else z[torch.arange(z.shape[0], device=z.device), receiver_idx].unsqueeze(1)
        return self._predict_from_transfer(local, transferred, base_pred)

    def _predict_from_transfer(
        self, z: torch.Tensor, transferred: torch.Tensor, base_pred: torch.Tensor,
    ) -> torch.Tensor:
        correction = self._predict_head(transferred) - self._predict_head(z)
        return base_pred + correction

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        prior_adj: object | None = None,
        return_aux: bool = False,
        *,
        update_graph_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        required = {"x", "x_mask", "node_active", "valid_history_len"}
        missing = required.difference(batch)
        if missing:
            raise KeyError(f"Missing batch keys: {sorted(missing)}")
        x = batch["x"]
        x_mask = batch["x_mask"]
        node_active = batch["node_active"].to(device=x.device, dtype=torch.bool)
        valid_history_len = batch["valid_history_len"].to(device=x.device)
        if x.shape[1] != self.lookback:
            raise ValueError(f"Expected lookback={self.lookback}, got {x.shape[1]}")

        # Defense in depth: inactive/holdout histories are removed even if a
        # caller supplies inconsistent nonzero x or x_mask tensors.
        active_time = node_active.unsqueeze(1)
        safe_mask = (x_mask > 0) & active_time
        safe_x = torch.where(safe_mask, x, torch.zeros_like(x))
        safe_history = torch.where(
            node_active, valid_history_len, torch.zeros_like(valid_history_len)
        )

        if self.use_last_value_anchor:
            last_valid = self._extract_last_valid(safe_x, safe_mask)
            encoder_x = torch.where(
                safe_mask, safe_x - last_valid, torch.zeros_like(safe_x)
            )
        else:
            last_valid = torch.zeros(
                (x.shape[0], 1, x.shape[2]), device=x.device, dtype=x.dtype
            )
            encoder_x = safe_x

        if self.local_linear is not None:
            # Channel-independent linear forecast: (B, N, L) -> (B, N, H) -> (B, H, N)
            local_delta = self.local_linear(encoder_x.transpose(1, 2)).transpose(1, 2)
            base_pred = last_valid + local_delta
        else:
            base_pred = last_valid.expand(-1, self.horizon, -1)

        z, q = self.encoder(encoder_x, safe_mask, safe_history, node_active)

        cand_mask = self.graph_updater(
            z.detach(),
            node_active,
            prior_adj,
            update_state=update_graph_state,
        )
        prior_attr = self.graph_updater._as_prior(
            prior_adj, z.shape[1], z.device, z.dtype
        )
        transferred, u_hat, adj_weights = self.utility_transfer(
            z,
            q,
            cand_mask,
            node_active,
            prior_attr=prior_attr,
        )
        pred = self._predict_from_transfer(z, transferred, base_pred)
        if not return_aux:
            return pred
        return pred, {
            "u_hat": u_hat,
            "adj_weights": adj_weights,
            "z": z,
            "q": q,
            "cand_mask": cand_mask,
            "base_pred": base_pred,
        }
