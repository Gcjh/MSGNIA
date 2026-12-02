"""Objective-guided MSGNIA refinement for the Cora redesign.

The module implements the first-order trust-region step already derived in the
paper.  It is label-free and deterministic conditional on the learned VGAE and
anchor bank.  The returned correction never exceeds the target-specific tau.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from model.atkgen import MSGNIAOutput, cross_mode_references


class ObjectiveGuidedMSGNIA(nn.Module):
    """Deterministic semantic attention plus a bounded joint-objective step."""

    def __init__(
        self,
        center_anchors: Tensor,
        alpha: float = 1.0,
        beta: float = 1.0,
        direction_temperature: float = 1.0,
        attention_temperature: float = 0.5,
    ) -> None:
        super().__init__()
        if alpha < 0 or beta < 0:
            raise ValueError("alpha and beta must be non-negative")
        if alpha == 0 and beta == 0:
            raise ValueError("alpha and beta cannot both be zero")
        if direction_temperature <= 0 or attention_temperature <= 0:
            raise ValueError("temperatures must be positive")
        self.register_buffer("center_anchors", center_anchors.detach().clone())
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.direction_temperature = float(direction_temperature)
        self.attention_temperature = float(attention_temperature)

    def forward(self, target: Tensor, anchors: Tensor, tau: Tensor) -> MSGNIAOutput:
        logits = F.cosine_similarity(target.unsqueeze(1), anchors, dim=-1)
        weights = torch.softmax(logits / self.attention_temperature, dim=1)
        coarse = torch.sum(weights.unsqueeze(-1) * anchors, dim=1)

        direction, midpoint = cross_mode_references(target, self.center_anchors)
        projection = ((coarse - midpoint) * direction).sum(dim=-1)
        direction_scale = (
            self.alpha
            * self.direction_temperature
            * torch.sigmoid(-self.direction_temperature * projection)
        )
        direction_step = direction_scale.unsqueeze(1) * direction
        distance_step = 2.0 * self.beta * (coarse - target)
        proposal = direction_step + distance_step
        proposal_norm = proposal.norm(dim=1, keepdim=True)
        radius = tau.reshape(-1, 1).clamp_min(0.0)
        correction = radius * proposal / proposal_norm.clamp_min(1e-12)
        correction = torch.where(proposal_norm.gt(0), correction, torch.zeros_like(correction))
        return MSGNIAOutput(coarse, correction, coarse + correction, weights)
