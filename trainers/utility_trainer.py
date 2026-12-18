from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import torch
from torch import nn
from torch.nn import functional as F

from evaluation.metrics import masked_mae
from models.htu_forecaster import HTUForecaster


UtilityLossType = Literal["huber", "ranking"]
UTILITY_MOMENT_NAMES = ("utility_samples", "sum_u", "sum_delta", "sum_u2", "sum_delta2", "sum_u_delta")


def utility_correlation(moments: list[float]) -> float:
    """Pearson correlation, also valid for moments pooled across batches."""
    count, u, delta, u2, delta2, u_delta = moments
    variance_u = count * u2 - u * u
    variance_delta = count * delta2 - delta * delta
    if count < 2 or variance_u <= 0 or variance_delta <= 0:
        return 0.0
    correlation = (count * u_delta - u * delta) / (variance_u * variance_delta) ** 0.5
    return max(-1.0, min(1.0, correlation))


@dataclass
class HTUTrainerConfig:
    utility_loss_type: UtilityLossType = "huber"
    utility_loss_weight: float = 1.0
    utility_huber_delta: float = 0.01
    max_counterfactual_edges: int = 32
    counterfactual_add_weight: float = 0.2
    lambda_short: float = 1.0
    lambda_long: float = 1.0
    short_history_threshold: float | None = None
    use_grad_approx: bool = False
    use_primal_dual: bool = False
    primal_dual_epsilon: float = 0.0
    primal_dual_lr: float = 1.0e-2
    long_reference_loss: float | None = None
    use_distill: bool = False
    distill_weight: float = 0.0

    def __post_init__(self) -> None:
        if self.utility_loss_type not in {"huber", "ranking"}:
            raise ValueError("utility_loss_type must be 'huber' or 'ranking'")
        if self.utility_huber_delta <= 0:
            raise ValueError("utility_huber_delta must be positive")
        if self.max_counterfactual_edges <= 0:
            raise ValueError("max_counterfactual_edges must be positive")
        if not 0 < self.counterfactual_add_weight < 1:
            raise ValueError("counterfactual_add_weight must be in (0, 1)")


class HTUTrainer:
    """Joint forecasting and explicit local counterfactual utility trainer."""

    def __init__(
        self,
        model: HTUForecaster,
        optimizer: torch.optim.Optimizer | None = None,
        config: HTUTrainerConfig | None = None,
        *,
        distill_hook: Callable[
            [HTUForecaster, dict[str, torch.Tensor], torch.Tensor], torch.Tensor
        ]
        | None = None,
    ) -> None:
        self.model = model
        self.config = config or HTUTrainerConfig()
        self.optimizer = optimizer or torch.optim.Adam(model.parameters(), lr=1.0e-3)
        self.distill_hook = distill_hook
        device = next(model.parameters()).device
        self.mu = torch.zeros((), device=device)

    @staticmethod
    def _node_losses(
        prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        valid = mask > 0
        error = torch.where(valid, (prediction - target).abs(), torch.zeros_like(prediction))
        count = valid.sum(dim=1).clamp_min(1).to(error.dtype)
        return error.sum(dim=1) / count

    @staticmethod
    def _group_loss(
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor,
        node_group: torch.Tensor,
    ) -> torch.Tensor:
        group_mask = mask * node_group.unsqueeze(1).to(mask.dtype)
        return masked_mae(prediction, target, group_mask)

    def _forecast_loss(
        self,
        prediction: torch.Tensor,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        target, mask = batch["y"], batch["y_mask"]
        active = batch["node_active"].to(torch.bool)
        history = batch["valid_history_len"]
        if self.config.short_history_threshold is None:
            active_history = history[active]
            threshold = (
                active_history.median()
                if active_history.numel()
                else history.new_zeros(())
            )
        else:
            threshold = history.new_tensor(self.config.short_history_threshold)
        short_nodes = active & (history <= threshold)
        long_nodes = active & ~short_nodes
        short_loss = self._group_loss(prediction, target, mask, short_nodes)
        long_loss = self._group_loss(prediction, target, mask, long_nodes)
        forecast_loss = (
            self.config.lambda_short * short_loss
            + self.config.lambda_long * long_loss
        )
        return forecast_loss, short_loss, long_loss

    @staticmethod
    def _balanced_edge_sample(
        existing: torch.Tensor,
        addable: torch.Tensor,
        candidates: torch.Tensor,
        maximum: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        existing_idx = existing.nonzero(as_tuple=False)
        preferred_idx = (addable & candidates).nonzero(as_tuple=False)
        exploration_idx = (addable & ~candidates).nonzero(as_tuple=False)

        def take(indices: torch.Tensor, count: int) -> torch.Tensor:
            if indices.shape[0] <= count:
                return indices
            order = torch.randperm(indices.shape[0], device=indices.device)[:count]
            return indices[order]

        delete_count = max(max(1, maximum // 2), maximum - len(preferred_idx) - len(exploration_idx))
        selected_existing = take(existing_idx, delete_count)
        additions = maximum - len(selected_existing)
        preferred = take(preferred_idx, additions)
        exploration = take(exploration_idx, additions - len(preferred))
        return selected_existing, torch.cat((preferred, exploration), dim=0)

    def _counterfactual_targets(
        self,
        batch: dict[str, torch.Tensor],
        prediction: torch.Tensor,
        aux: dict[str, torch.Tensor],
        selected_existing: torch.Tensor,
        selected_addable: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        selected = torch.cat((selected_existing, selected_addable), dim=0)
        if selected.numel() == 0:
            return selected, prediction.new_empty(0)
        b, i, j = selected.unbind(dim=1)
        row = torch.arange(b.numel(), device=b.device)
        deleting = row < selected_existing.shape[0]
        with torch.no_grad():
            y = batch["y"][b, :, i].unsqueeze(-1)
            mask = batch["y_mask"][b, :, i].unsqueeze(-1)
            base_loss = self._node_losses(prediction.detach()[b, :, i].unsqueeze(-1), y, mask).squeeze(-1)
            incoming = aux["adj_weights"].detach()[b, i]
            edge_weight = incoming[row, j]
            # Keep an independent intervention size even if the current gate
            # rejects every source.
            alpha = self.config.counterfactual_add_weight

            # Deleting an edge removes its term from the original gate denominator.
            incoming = torch.where(
                deleting.unsqueeze(1),
                incoming / (1.0 - edge_weight).clamp_min(1.0e-6).unsqueeze(1),
                (1.0 - alpha) * incoming,
            )
            incoming[row, j] = torch.where(deleting, 0.0, alpha)
            alternative = self.model.predict_from_features(
                aux["z"].detach()[b], aux["q"].detach()[b], incoming,
                aux["base_pred"].detach()[b, :, i].unsqueeze(-1), receiver_idx=i,
            )
            alternative_loss = self._node_losses(alternative, y, mask).squeeze(-1)
            empirical = torch.where(deleting, alternative_loss - base_loss, base_loss - alternative_loss)
        return selected, empirical

    def _utility_loss(self, estimates: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if estimates.numel() == 0:
            return estimates.sum() * 0.0

        delta = self.config.utility_huber_delta
        calibration = F.smooth_l1_loss(estimates, targets.detach(), beta=delta)
        if self.config.utility_loss_type == "huber":
            return calibration

        # The ranking term orders utility. The calibration term preserves its zero
        # point and its units for the positive gate.
        pair_mask = torch.triu(
            torch.ones(estimates.numel(), estimates.numel(), device=estimates.device, dtype=torch.bool),
            diagonal=1,
        )
        target_diff = targets[:, None] - targets
        pair_mask &= target_diff.abs() > 1.0e-8
        estimate_diff = estimates[:, None] - estimates
        rank_cost = F.softplus(-target_diff.sign() * estimate_diff / delta)
        ranking = rank_cost.masked_fill(~pair_mask, 0).sum() / pair_mask.sum().clamp_min(1)
        return calibration + 0.25 * delta * ranking

    def _grad_approx_targets(
        self,
        prediction: torch.Tensor,
        batch: dict[str, torch.Tensor],
        adj_weights: torch.Tensor,
        selected: torch.Tensor,
    ) -> torch.Tensor:
        if selected.numel() == 0:
            return prediction.new_empty(0)
        if not adj_weights.requires_grad:
            return prediction.new_zeros(selected.shape[0])
        loss = masked_mae(prediction, batch["y"], batch["y_mask"])
        gradient = torch.autograd.grad(
            loss, adj_weights, retain_graph=True, create_graph=False, allow_unused=True
        )[0]
        if gradient is None:
            return prediction.new_zeros(selected.shape[0])
        b, i, j = selected.unbind(dim=1)
        return (-adj_weights[b, i, j] * gradient[b, i, j]).detach()

    def compute_losses(
        self,
        batch: dict[str, torch.Tensor],
        prior_adj: object | None = None,
        *,
        counterfactual_budget: int | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        prediction, aux = self.model(batch, prior_adj, return_aux=True)
        forecast_loss, short_loss, long_loss = self._forecast_loss(prediction, batch)

        active = batch["node_active"].to(torch.bool)
        active_pairs = active.unsqueeze(2) & active.unsqueeze(1)
        diagonal = torch.eye(
            active.shape[1], dtype=torch.bool, device=active.device
        ).unsqueeze(0)
        active_pairs &= ~diagonal
        supervisable = active_pairs & (batch["y_mask"] > 0).any(dim=1).unsqueeze(2)
        existing = supervisable & (aux["adj_weights"].detach() > 0)
        # Additions may come from zero-gated candidates or from the exploration
        # complement. The selected edges are scored explicitly below, so no
        # dense all-pairs utility MLP evaluation is introduced.
        addable = supervisable & ~existing
        selected_existing, selected_addable = self._balanced_edge_sample(
            existing, addable, aux["cand_mask"],
            self.config.max_counterfactual_edges if counterfactual_budget is None else counterfactual_budget,
        )
        selected, empirical = self._counterfactual_targets(
            batch,
            prediction,
            aux,
            selected_existing,
            selected_addable,
        )
        if self.config.use_grad_approx:
            empirical = self._grad_approx_targets(
                prediction, batch, aux["adj_weights"], selected
            )
        b, i, j = selected.unbind(dim=1)
        utility_estimates = aux["u_hat"][b, i, j]
        # Candidate estimates come from the original forward pass. Score only
        # the additional sampled edges outside its candidate set.
        outside = ~aux["cand_mask"][b, i, j]
        outside_indices = outside.nonzero().flatten()
        if outside_indices.numel():
            b_out, i_out, j_out = b[outside_indices], i[outside_indices], j[outside_indices]
            supervision_mask = torch.zeros_like(aux["cand_mask"])
            supervision_mask[b_out, i_out, j_out] = True
            prior_attr = self.model.graph_updater._as_prior(
                prior_adj, aux["z"].shape[1], aux["z"].device, aux["z"].dtype,
            )
            supervised_u = self.model.utility_transfer.estimate_utility(
                aux["z"], aux["q"], supervision_mask, prior_attr,
            )
            utility_estimates = utility_estimates.index_copy(
                0, outside_indices, supervised_u[b_out, i_out, j_out],
            )
        utility_loss = self._utility_loss(utility_estimates, empirical)

        total = forecast_loss + self.config.utility_loss_weight * utility_loss
        constraint = long_loss.detach().new_zeros(())
        if self.config.use_primal_dual:
            reference = (
                long_loss.detach()
                if self.config.long_reference_loss is None
                else long_loss.new_tensor(self.config.long_reference_loss)
            )
            constraint = long_loss - reference - self.config.primal_dual_epsilon
            total = total + self.mu.detach() * constraint
        distill_loss = total.new_zeros(())
        if self.config.use_distill and self.distill_hook is not None:
            distill_loss = self.distill_hook(self.model, batch, prediction)
            total = total + self.config.distill_weight * distill_loss

        with torch.no_grad():
            incoming = aux["adj_weights"].sum(dim=-1)
            candidates = aux["cand_mask"] & active_pairs
            active_count = active.sum()
            candidate_count = candidates.sum()
            accepted_count = (candidates & (aux["adj_weights"] > 0)).sum()
            u, target_u = utility_estimates.double(), empirical.double()
            moments = torch.stack((
                total.new_tensor(u.numel(), dtype=torch.float64),
                u.sum(), target_u.sum(), u.square().sum(), target_u.square().sum(),
                (u * target_u).sum(),
            ))
        details = {
            "prediction": prediction,
            "forecast_loss": forecast_loss,
            "avg_in_weight": incoming[active].sum() / active_count.clamp_min(1),
            "active_edge_ratio": accepted_count / candidate_count.clamp_min(1),
            "active_node_count": active_count,
            "candidate_count": candidate_count,
            "utility_moments": moments,
            "short_loss": short_loss,
            "long_loss": long_loss,
            "utility_loss": utility_loss,
            "distill_loss": distill_loss,
            "constraint": constraint,
            "counterfactual_count": total.new_tensor(float(selected.shape[0])),
            "counterfactual_delete_count": total.new_tensor(
                float(selected_existing.shape[0])
            ),
            "counterfactual_add_count": total.new_tensor(
                float(selected_addable.shape[0])
            ),
        }
        return total, details

    def train_step(
        self,
        batch: dict[str, torch.Tensor],
        prior_adj: object | None = None,
    ) -> dict[str, float]:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        total, details = self.compute_losses(batch, prior_adj)
        total.backward()

        utility_grad_sq = sum(
            parameter.grad.detach().square().sum()
            for parameter in self.model.utility_transfer.utility_mlp.parameters()
            if parameter.grad is not None
        )
        self.optimizer.step()

        if self.config.use_primal_dual:
            with torch.no_grad():
                self.mu = torch.clamp(
                    self.mu + self.config.primal_dual_lr * details["constraint"].detach(),
                    min=0.0,
                )

        output_tensors = {
            key: value.detach() for key, value in details.items()
            if key not in {"prediction", "utility_moments"}
        }
        output_tensors["loss"] = total.detach()
        output_tensors["utility_grad_norm"] = torch.as_tensor(utility_grad_sq, device=total.device).sqrt()
        output_tensors["mu"] = self.mu.detach()
        numbers = torch.cat((
            torch.stack(tuple(value.double() for value in output_tensors.values())),
            details["utility_moments"],
        )).cpu().tolist()
        output = dict(zip(output_tensors, numbers))
        moments = numbers[len(output_tensors):]
        output.update(zip(UTILITY_MOMENT_NAMES, moments))
        output["utility_corr"] = utility_correlation(moments)
        return output
