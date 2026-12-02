from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import Tensor
from sklearn.cluster import KMeans
import torch.nn.functional as F


@dataclass(frozen=True)
class AnchorBank:
    center: Tensor
    boundary: Tensor
    center_indices: Tensor
    boundary_indices: Tensor

    @property
    def global_anchors(self) -> Tensor:
        return torch.cat((self.center, self.boundary), dim=0)

    @property
    def global_indices(self) -> Tensor:
        return torch.cat((self.center_indices, self.boundary_indices), dim=0)


@torch.no_grad()
def farthest_point_indices(z: Tensor, count: int) -> Tensor:
    """FPS over observed benign representations; every returned anchor is a sample."""
    if count < 1 or count > z.size(0):
        raise ValueError(f"boundary anchor count must be in [1, {z.size(0)}]")
    selected = torch.empty(count, dtype=torch.long, device=z.device)
    center = z.mean(dim=0, keepdim=True)
    current = torch.argmin(torch.cdist(z, center).squeeze(1))
    min_dist = torch.full((z.size(0),), torch.inf, device=z.device)
    for i in range(count):
        selected[i] = current
        distance = (z - z[current]).square().sum(dim=1)
        min_dist = torch.minimum(min_dist, distance)
        min_dist[selected[: i + 1]] = -1.0
        current = torch.argmax(min_dist)
    return selected


@torch.no_grad()
def build_anchor_bank(z: Tensor, center_count: int, boundary_count: int, seed: int = 0) -> AnchorBank:
    """Paper Eqs. 5-6: K-Means followed by nearest observed medoids, plus FPS."""
    if center_count < 1 or center_count > z.size(0):
        raise ValueError(f"center anchor count must be in [1, {z.size(0)}]")
    z_cpu = z.detach().float().cpu().numpy()
    kmeans = KMeans(n_clusters=center_count, n_init=10, random_state=seed).fit(z_cpu)
    medoid_indices: list[int] = []
    for cluster_id, centroid in enumerate(kmeans.cluster_centers_):
        members = np.flatnonzero(kmeans.labels_ == cluster_id)
        distances = np.square(z_cpu[members] - centroid).sum(axis=1)
        medoid_indices.append(int(members[int(distances.argmin())]))
    center_idx = torch.tensor(medoid_indices, dtype=torch.long, device=z.device)
    boundary_idx = farthest_point_indices(z, boundary_count)
    return AnchorBank(z[center_idx], z[boundary_idx], center_idx, boundary_idx)


@torch.no_grad()
def nearest_observed(z: Tensor, query: Tensor, chunk_size: int = 65536) -> tuple[Tensor, Tensor]:
    query = query.reshape(1, -1)
    best_distance = torch.tensor(torch.inf, device=z.device)
    best_index = torch.zeros((), dtype=torch.long, device=z.device)
    for start in range(0, z.size(0), chunk_size):
        block = z[start : start + chunk_size]
        distance = (block - query).square().sum(dim=1)
        value, local_index = distance.min(dim=0)
        if value < best_distance:
            best_distance = value
            best_index = local_index + start
    return z[best_index], best_index


@torch.no_grad()
def target_anchor_set(
    z: Tensor,
    edge_index: Tensor,
    target_index: int,
    bank: AnchorBank,
) -> tuple[Tensor, Tensor]:
    """Paper Eqs. 7-8, including projection of neighbor mean to an observed node."""
    target = torch.tensor(target_index, device=edge_index.device)
    row, col = edge_index
    neighbors = col[row == target]
    neighbor_mean = z[target_index] if neighbors.numel() == 0 else z[neighbors].mean(dim=0)
    neighbor_anchor, neighbor_index = nearest_observed(z, neighbor_mean)
    anchors = torch.cat((bank.global_anchors, z[target_index].unsqueeze(0), neighbor_anchor.unsqueeze(0)), dim=0)
    indices = torch.cat(
        (
            bank.global_indices,
            torch.tensor([target_index], device=z.device),
            neighbor_index.reshape(1),
        )
    )
    return anchors, indices


def _minmax(values: Tensor) -> Tensor:
    return (values - values.min()) / (values.max() - values.min()).clamp_min(1e-12)


@torch.no_grad()
def gated_observed_preimage(
    z: Tensor,
    target_index: int,
    refined: Tensor,
    candidate_indices: Tensor,
    clean_x: Tensor,
    edge_index: Tensor,
    angular_weight: float = 1.0,
    gate_fraction: float = 0.01,
    minimum_gate_size: int = 5,
) -> tuple[Tensor, Tensor, Tensor]:
    """Two-stage preimage: neighborhood-feature contrast, then latent fidelity.

    The gate prevents latent fidelity from collapsing the selection back to the
    target mode.  The second stage gives the learned refined representation a
    decisive role instead of adding a numerically dominated soft penalty.
    """
    if not 0.0 <= angular_weight <= 1.0:
        raise ValueError("angular_weight must lie in [0, 1]")
    if not 0.0 < gate_fraction <= 1.0:
        raise ValueError("gate_fraction must lie in (0, 1]")
    if minimum_gate_size < 1:
        raise ValueError("minimum_gate_size must be positive")
    candidates = z[candidate_indices]
    candidate_features = clean_x[candidate_indices]
    row, col = edge_index
    neighbors = col[row == target_index]
    local_feature = (
        clean_x[target_index] if neighbors.numel() == 0 else clean_x[neighbors].mean(dim=0)
    )
    feature_origin = clean_x.mean(dim=0)
    euclidean = _minmax(torch.norm(candidate_features - local_feature, dim=1))
    angular = _minmax(
        1.0
        - F.cosine_similarity(
            candidate_features - feature_origin.reshape(1, -1),
            (local_feature - feature_origin).reshape(1, -1),
            dim=1,
        )
    )
    contrast = (1.0 - angular_weight) * euclidean + angular_weight * angular
    gate_size = min(
        candidate_indices.numel(),
        max(minimum_gate_size, int(math.ceil(gate_fraction * candidate_indices.numel()))),
    )
    gate = torch.topk(contrast, k=gate_size, largest=True, sorted=False).indices
    fidelity_distance = torch.norm(candidates[gate] - refined.reshape(1, -1), dim=1)
    local = gate[fidelity_distance.argmin()]
    source = candidate_indices[local]
    return clean_x[source], source, contrast[local]
