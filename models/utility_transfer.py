from __future__ import annotations

import math
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F


GateType = Literal[
    "utility_relu", "softmax_attn", "sparsemax", "cosine_sim", "no_graph"
]
GATE_TYPES: tuple[GateType, ...] = (
    "utility_relu",
    "softmax_attn",
    "sparsemax",
    "cosine_sim",
    "no_graph",
)


def _sparsemax(logits: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Sparsemax projection (Martins & Astudillo, 2016)."""
    shifted = logits - logits.max(dim=dim, keepdim=True).values
    sorted_logits, _ = torch.sort(shifted, descending=True, dim=dim)
    ranks = torch.arange(
        1, logits.shape[dim] + 1, device=logits.device, dtype=logits.dtype
    )
    shape = [1] * logits.ndim
    shape[dim] = -1
    ranks = ranks.view(shape)
    cumulative = sorted_logits.cumsum(dim)
    support = 1 + ranks * sorted_logits > cumulative
    support_size = support.sum(dim=dim, keepdim=True).clamp_min(1)
    tau = (cumulative.gather(dim, support_size - 1) - 1) / support_size.to(logits.dtype)
    return torch.clamp(shifted - tau, min=0.0)


class TransferUtilityLayer(nn.Module):
    """Estimate directed transfer utility and aggregate only selected sources.

    ``cand_mask[b, i, j]`` denotes a candidate directed edge ``j -> i``.
    The MLP is evaluated only on selected candidates; dense tensors are used at
    the boundary solely for convenient batching and counterfactual overrides.
    """

    def __init__(
        self,
        hidden_dim: int,
        *,
        utility_hidden_dim: int | None = None,
        prior_attr_dim: int = 1,
        delta: float = 0.0,
        eta: float = 1.0,
        gate_type: GateType = "utility_relu",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if gate_type not in GATE_TYPES:
            raise ValueError(f"Unknown gate_type={gate_type!r}")
        if eta <= 0:
            raise ValueError("eta must be positive")
        self.hidden_dim = int(hidden_dim)
        self.prior_attr_dim = int(prior_attr_dim)
        self.delta = float(delta)
        self.eta = float(eta)
        self.gate_type = gate_type
        if self.gate_type == "utility_relu":
            self.raw_scale = nn.Parameter(torch.tensor(math.log(15.0)))

        utility_hidden_dim = utility_hidden_dim or hidden_dim
        utility_input_dim = 3 * hidden_dim + 8 + self.prior_attr_dim
        self.utility_mlp = nn.Sequential(
            nn.Linear(utility_input_dim, utility_hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(utility_hidden_dim, 1),
        )
        # A neutral, very small positive initial transfer gives the sampler
        # deletions from the candidate set and additions from its complement on
        # the first step. Explicit utility targets then learn edge differences;
        # the gate remains free to reject every edge by moving below ``delta``.
        nn.init.zeros_(self.utility_mlp[-1].weight)
        nn.init.constant_(self.utility_mlp[-1].bias, self.delta + 0.01)
        # Deterministic decoding keeps edge interventions on the same encoded window.
        self.message_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim, bias=False), nn.GELU()
        )

    @staticmethod
    def _valid_edges(cand_mask: torch.Tensor, node_active: torch.Tensor) -> torch.Tensor:
        valid = cand_mask.to(torch.bool)
        valid = valid & node_active.unsqueeze(2) & node_active.unsqueeze(1)
        diagonal = torch.eye(valid.shape[1], dtype=torch.bool, device=valid.device)
        return valid & ~diagonal.unsqueeze(0)

    def estimate_utility(
        self,
        z: torch.Tensor,
        q: torch.Tensor,
        valid_edges: torch.Tensor,
        prior_attr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        batch_size, node_count, _ = z.shape
        indices = valid_edges.nonzero(as_tuple=False)
        u_hat = z.new_zeros((batch_size, node_count, node_count))
        if indices.numel() == 0:
            return u_hat

        b, i, j = indices.unbind(dim=1)
        z_i, z_j = z[b, i], z[b, j]
        q_i, q_j = q[b, i], q[b, j]
        if prior_attr is None:
            edge_attr = z.new_zeros((indices.shape[0], self.prior_attr_dim))
        else:
            if prior_attr.ndim == 2:
                prior_attr = prior_attr.unsqueeze(0).expand(batch_size, -1, -1)
            if prior_attr.ndim == 3:
                edge_attr = prior_attr[b, i, j].unsqueeze(-1)
            elif prior_attr.ndim == 4:
                edge_attr = prior_attr[b, i, j]
            else:
                raise ValueError("prior_attr must have shape (N,N), (B,N,N), or (B,N,N,S)")
            if edge_attr.shape[-1] != self.prior_attr_dim:
                raise ValueError(
                    f"Expected prior_attr final dimension {self.prior_attr_dim}"
                )

        features = torch.cat((z_i, z_j, z_j - z_i, q_i, q_j, edge_attr), dim=-1)
        values = self.utility_mlp(features).squeeze(-1)
        # index_put is differentiable with respect to ``values``.
        u_hat = u_hat.index_put((b, i, j), values)
        return u_hat

    def _weights(
        self,
        z: torch.Tensor,
        u_hat: torch.Tensor,
        valid_edges: torch.Tensor,
    ) -> torch.Tensor:
        valid_float = valid_edges.to(z.dtype)
        if self.gate_type == "no_graph":
            return torch.zeros_like(u_hat)
        if self.gate_type == "utility_relu":
            scale = self.raw_scale.exp()
            positive = F.relu(scale * (u_hat - self.delta)) * valid_float
            return positive / (self.eta + positive.sum(dim=-1, keepdim=True))
        if self.gate_type == "softmax_attn":
            logits = u_hat.masked_fill(~valid_edges, -torch.inf)
            has_edge = valid_edges.any(dim=-1, keepdim=True)
            logits = torch.where(has_edge, logits, torch.zeros_like(logits))
            return torch.softmax(logits, dim=-1) * valid_float
        if self.gate_type == "sparsemax":
            logits = u_hat.masked_fill(~valid_edges, -1.0e9)
            weights = _sparsemax(logits, dim=-1) * valid_float
            return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
        if self.gate_type == "cosine_sim":
            normalized = F.normalize(z, dim=-1, eps=1.0e-8)
            similarity = torch.einsum("bid,bjd->bij", normalized, normalized)
            positive = F.relu(similarity) * valid_float
            return positive / (self.eta + positive.sum(dim=-1, keepdim=True))
        raise AssertionError("unreachable gate type")

    def aggregate_from_weights(
        self, z: torch.Tensor, adj_weights: torch.Tensor, *, receiver_idx: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if receiver_idx is not None:
            receiver = z[torch.arange(z.shape[0], device=z.device), receiver_idx].unsqueeze(1)
            message = torch.einsum("bj,bjd->bd", adj_weights, z).unsqueeze(1)
            return receiver + self.message_projection(message)
        if adj_weights.shape != (z.shape[0], z.shape[1], z.shape[1]):
            raise ValueError("adj_weights must have shape (B, N, N)")
        message = torch.einsum("bij,bjd->bid", adj_weights, z)
        # The local z branch is always retained; all-zero weights are a valid choice.
        return z + self.message_projection(message)

    def forward(
        self,
        z: torch.Tensor,
        q: torch.Tensor,
        cand_mask: torch.Tensor,
        node_active: torch.Tensor,
        *,
        prior_attr: torch.Tensor | None = None,
        edge_override: torch.Tensor | None = None,
        drop_edge_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if z.ndim != 3 or q.shape[:2] != z.shape[:2] or q.shape[-1] != 4:
            raise ValueError("Expected z=(B,N,D) and q=(B,N,4)")
        valid_edges = self._valid_edges(cand_mask, node_active.to(torch.bool))
        u_hat = self.estimate_utility(z, q, valid_edges, prior_attr)
        # The counterfactual objective calibrates utility. Forecast gradients
        # train the transfer scale and message path without repurposing the score.
        gate_utility = u_hat.detach() if self.gate_type == "utility_relu" else u_hat
        adj_weights = self._weights(z, gate_utility, valid_edges)

        if edge_override is not None:
            if edge_override.shape != adj_weights.shape:
                raise ValueError("edge_override must have shape (B, N, N)")
            active_edges = node_active.unsqueeze(2) & node_active.unsqueeze(1)
            diagonal = torch.eye(z.shape[1], dtype=torch.bool, device=z.device).unsqueeze(0)
            adj_weights = torch.where(
                active_edges & ~diagonal,
                edge_override.to(adj_weights.dtype),
                torch.zeros_like(adj_weights),
            )
        if drop_edge_mask is not None:
            adj_weights = adj_weights.masked_fill(drop_edge_mask.to(torch.bool), 0.0)

        transferred = self.aggregate_from_weights(z, adj_weights)
        transferred = transferred * node_active.unsqueeze(-1).to(transferred.dtype)
        return transferred, u_hat, adj_weights
