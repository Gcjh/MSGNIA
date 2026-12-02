from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class MSGNIAOutput:
    coarse: Tensor
    correction: Tensor
    refined: Tensor
    weights: Tensor


class ConvexSemanticAttention(nn.Module):
    """Paper Eqs. 9-10: query/key attention followed by a simplex softmax."""

    def __init__(self, latent_dim: int):
        super().__init__()
        self.query = nn.Linear(latent_dim, latent_dim, bias=False)
        self.key = nn.Linear(latent_dim, latent_dim, bias=False)

    def forward(self, target: Tensor, anchors: Tensor) -> tuple[Tensor, Tensor]:
        # target [B,D], anchors [B,M,D]
        logits = torch.bmm(self.query(target).unsqueeze(1), self.key(anchors).transpose(1, 2)).squeeze(1)
        weights = torch.softmax(logits, dim=-1)
        coarse = torch.sum(weights.unsqueeze(-1) * anchors, dim=1)
        return coarse, weights


class BoundedRefinement(nn.Module):
    """Paper Eqs. 14-15: MLP proposal projected onto the target-specific tau ball."""

    def __init__(self, latent_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * latent_dim, hidden_dim),
            nn.Softplus(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, coarse: Tensor, target: Tensor, tau: Tensor) -> Tensor:
        proposal = self.mlp(torch.cat((coarse, target), dim=-1))
        norm = proposal.norm(dim=-1, keepdim=True)
        radius = tau.reshape(-1, 1).clamp_min(0.0)
        return radius * proposal / torch.maximum(norm, radius).clamp_min(1e-12)


class MSGNIA(nn.Module):
    def __init__(self, latent_dim: int = 32, hidden_dim: int = 128):
        super().__init__()
        self.attention = ConvexSemanticAttention(latent_dim)
        self.refinement = BoundedRefinement(latent_dim, hidden_dim)

    def forward(self, target: Tensor, anchors: Tensor, tau: Tensor) -> MSGNIAOutput:
        coarse, weights = self.attention(target, anchors)
        correction = self.refinement(coarse, target, tau)
        return MSGNIAOutput(coarse, correction, coarse + correction, weights)


def cross_mode_references(target: Tensor, center_anchors: Tensor) -> tuple[Tensor, Tensor]:
    distances = torch.cdist(target, center_anchors)
    near = center_anchors[distances.argmin(dim=1)]
    far = center_anchors[distances.argmax(dim=1)]
    direction = F.normalize(far - near, p=2, dim=-1)
    midpoint = 0.5 * (far + near)
    return direction, midpoint


def direction_distance_loss(
    refined: Tensor,
    target: Tensor,
    center_anchors: Tensor,
    alpha: float = 1.0,
    beta: float = 1.0,
    temperature: float = 1.0,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Paper Eqs. 19-21; uses only unlabeled benign representations."""
    direction, midpoint = cross_mode_references(target, center_anchors)
    projection = ((refined - midpoint) * direction).sum(dim=-1)
    direction_loss = F.softplus(-temperature * projection).mean()
    distance_loss = -(refined - target).square().sum(dim=-1).mean()
    total = alpha * direction_loss + beta * distance_loss
    return total, {"direction": direction_loss, "distance": distance_loss}


def _minmax(values: Tensor) -> Tensor:
    minimum = values.min()
    maximum = values.max()
    return (values - minimum) / (maximum - minimum).clamp_min(1e-12)


@torch.no_grad()
def select_edges(
    target_index: int,
    refined: Tensor,
    z: Tensor,
    edge_index: Tensor,
    center_anchors: Tensor,
    edge_budget: int = 1,
) -> tuple[Tensor, Tensor]:
    """Topology-first attachment: shortest target path, then semantic score."""
    row, col = edge_index
    neighbors = col[row == target_index]
    candidates = torch.unique(torch.cat((torch.tensor([target_index], device=z.device), neighbors)))
    target = z[target_index].unsqueeze(0)
    direction, _ = cross_mode_references(target, center_anchors)
    vulnerability = (z[candidates] * direction.squeeze(0)).sum(dim=-1)
    homogeneity = F.cosine_similarity(z[candidates], refined.reshape(1, -1), dim=-1)
    score = _minmax(vulnerability) * _minmax(homogeneity)
    count = min(edge_budget, candidates.numel())
    target_local = torch.nonzero(candidates == target_index, as_tuple=False).flatten()
    if target_local.numel() != 1:
        raise RuntimeError("target node must occur exactly once in its candidate set")
    if count == 1:
        chosen_local = target_local
    else:
        remaining = torch.nonzero(candidates != target_index, as_tuple=False).flatten()
        extra = torch.topk(score[remaining], k=count - 1, largest=True, sorted=True).indices
        chosen_local = torch.cat((target_local, remaining[extra]))
    return candidates[chosen_local], score[chosen_local]
