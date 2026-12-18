from __future__ import annotations

from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F


UpdateMode = Literal[
    "selective_incremental", "arrival_only", "periodic", "fixed_prior", "full_recompute"
]
UPDATE_MODES: tuple[UpdateMode, ...] = (
    "selective_incremental",
    "arrival_only",
    "periodic",
    "fixed_prior",
    "full_recompute",
)


class GrowingGraphUpdater(nn.Module):
    """Generate sparse candidates and optionally maintain chronological graph state."""

    def __init__(
        self,
        *,
        top_k: int = 8,
        exploration_k: int = 1,
        update_mode: UpdateMode = "selective_incremental",
        periodic_interval: int = 10,
        similarity_chunk_size: int = 128,
    ) -> None:
        super().__init__()
        if update_mode not in UPDATE_MODES:
            raise ValueError(f"Unknown update_mode={update_mode!r}")
        if top_k < 0 or exploration_k < 0:
            raise ValueError("top_k and exploration_k must be non-negative")
        if periodic_interval <= 0 or similarity_chunk_size <= 0:
            raise ValueError("periodic_interval and similarity_chunk_size must be positive")
        self.top_k = int(top_k)
        self.exploration_k = int(exploration_k)
        self.update_mode = update_mode
        self.periodic_interval = int(periodic_interval)
        self.similarity_chunk_size = int(similarity_chunk_size)
        self.register_buffer("A_state", torch.empty(0, 0, dtype=torch.bool), persistent=False)
        self.register_buffer("_seen_active", torch.empty(0, dtype=torch.bool), persistent=False)
        self._update_step = 0

    def reset_state(self, node_count: int | None = None, device: torch.device | None = None) -> None:
        if node_count is None:
            self.A_state = torch.empty(0, 0, dtype=torch.bool, device=device)
            self._seen_active = torch.empty(0, dtype=torch.bool, device=device)
        else:
            self.A_state = torch.zeros(node_count, node_count, dtype=torch.bool, device=device)
            self._seen_active = torch.zeros(node_count, dtype=torch.bool, device=device)
        self._update_step = 0

    @staticmethod
    def _as_prior(
        prior_adj: object | None,
        node_count: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        if prior_adj is None:
            return None
        if isinstance(prior_adj, torch.Tensor):
            if prior_adj.layout != torch.strided:
                prior_adj = prior_adj.to_dense()
            prior = prior_adj.to(device=device, dtype=dtype)
        elif hasattr(prior_adj, "toarray"):
            prior = torch.as_tensor(prior_adj.toarray(), device=device, dtype=dtype)
        else:
            prior = torch.as_tensor(prior_adj, device=device, dtype=dtype)
        if prior.shape != (node_count, node_count):
            raise ValueError(f"prior_adj must have shape ({node_count}, {node_count})")
        return prior

    def _topk_candidates(self, z: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        batch_size, node_count, _ = z.shape
        candidates = torch.zeros(
            batch_size, node_count, node_count, dtype=torch.bool, device=z.device
        )
        k = min(self.top_k, max(node_count - 1, 0))
        if k == 0:
            return candidates
        normalized = F.normalize(z, dim=-1, eps=1.0e-8)
        source_active = active.unsqueeze(1)
        for start in range(0, node_count, self.similarity_chunk_size):
            stop = min(start + self.similarity_chunk_size, node_count)
            score = torch.einsum("bcd,bnd->bcn", normalized[:, start:stop], normalized)
            valid = source_active.expand(-1, stop - start, -1).clone()
            valid &= active[:, start:stop].unsqueeze(-1)
            target_ids = torch.arange(start, stop, device=z.device)
            valid.scatter_(2, target_ids.view(1, -1, 1).expand(batch_size, -1, 1), False)
            score = score.masked_fill(~valid, -torch.inf)
            top_indices = score.topk(k, dim=-1).indices
            selected_valid = valid.gather(2, top_indices)
            block = candidates[:, start:stop]
            block.scatter_(2, top_indices, selected_valid)
        return candidates

    def _exploration_candidates(self, active: torch.Tensor) -> torch.Tensor:
        batch_size, node_count = active.shape
        result = torch.zeros(
            batch_size, node_count, node_count, dtype=torch.bool, device=active.device
        )
        k = min(self.exploration_k, max(node_count - 1, 0))
        if not self.training or k == 0:
            return result
        random_score = torch.rand(
            batch_size, node_count, node_count, device=active.device
        )
        valid = active.unsqueeze(2) & active.unsqueeze(1)
        diagonal = torch.eye(node_count, dtype=torch.bool, device=active.device).unsqueeze(0)
        valid &= ~diagonal
        random_score = random_score.masked_fill(~valid, -torch.inf)
        indices = random_score.topk(k, dim=-1).indices
        selected_valid = valid.gather(2, indices)
        result.scatter_(2, indices, selected_valid)
        return result

    def forward(
        self,
        z: torch.Tensor,
        node_active: torch.Tensor,
        prior_adj: object | None = None,
        *,
        update_state: bool = False,
        return_deltas: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if z.ndim != 3 or node_active.shape != z.shape[:2]:
            raise ValueError("Expected z=(B,N,D) and node_active=(B,N)")
        batch_size, node_count, _ = z.shape
        active = node_active.to(torch.bool)
        prior = self._as_prior(prior_adj, node_count, z.device, z.dtype)
        active_edges = active.unsqueeze(2) & active.unsqueeze(1)
        diagonal = torch.eye(node_count, dtype=torch.bool, device=z.device).unsqueeze(0)

        prior_mask = torch.zeros_like(active_edges)
        if prior is not None:
            prior_mask = (prior > 0).unsqueeze(0).expand(batch_size, -1, -1)
            prior_mask = prior_mask & active_edges & ~diagonal

        if self.update_mode == "fixed_prior":
            current = prior_mask
        else:
            current = prior_mask | self._topk_candidates(z, active)
            current |= self._exploration_candidates(active)
            current &= active_edges & ~diagonal

        if self.A_state.shape != (node_count, node_count) or self.A_state.device != z.device:
            self.reset_state(node_count, z.device)
        state_batch = self.A_state.unsqueeze(0).expand(batch_size, -1, -1)
        seen = self._seen_active
        active_any = active.any(dim=0)
        newly_active = active_any & ~seen
        arrival_incident = newly_active.view(1, -1, 1) | newly_active.view(1, 1, -1)
        delta_arrival = current & arrival_incident
        delta_history = current & ~state_batch & ~arrival_incident

        if self.update_mode == "arrival_only":
            candidates = state_batch | delta_arrival
            if not self.A_state.any():
                candidates = current
        elif self.update_mode == "periodic":
            recompute = (self._update_step % self.periodic_interval == 0) or not self.A_state.any()
            candidates = current if recompute else state_batch & active_edges
        elif self.update_mode == "selective_incremental":
            candidates = state_batch | current
        elif self.update_mode in {"full_recompute", "fixed_prior"}:
            candidates = current
        else:
            raise AssertionError("unreachable update mode")
        candidates = candidates & active_edges & ~diagonal

        if update_state:
            # A_state is a union over a chronological batch; callers should only
            # enable this flag when batches are processed in temporal order.
            self.A_state = candidates.any(dim=0).detach()
            self._seen_active = active_any.detach()
            self._update_step += 1

        if return_deltas:
            return candidates, delta_arrival, delta_history
        return candidates
