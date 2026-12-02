from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from sklearn.neighbors import NearestNeighbors


@dataclass
class ManifoldGeometry:
    """Finite-sample geometry used by paper Eqs. 34-37."""

    z: Tensor
    neighbor_indices: np.ndarray
    neighbor_distances: np.ndarray
    graph: csr_matrix
    curvature: float
    curvature_max: float
    curvature_quantile: float
    epsilon: float
    all_pairs: np.ndarray | None = None

    @classmethod
    def fit(
        cls,
        z: Tensor,
        neighbors: int = 20,
        variance: float = 0.95,
        curvature_quantile: float = 0.95,
    ) -> "ManifoldGeometry":
        if z.size(0) <= neighbors:
            raise ValueError("geometry requires more samples than k-nearest neighbors")
        if not 0.5 <= curvature_quantile < 1.0:
            raise ValueError("curvature_quantile must be in [0.5, 1.0)")
        z_np = z.detach().float().cpu().numpy()
        knn = NearestNeighbors(n_neighbors=neighbors + 1, metric="euclidean", n_jobs=-1).fit(z_np)
        distances, indices = knn.kneighbors(z_np, return_distance=True)
        # Drop each point itself.
        distances, indices = distances[:, 1:], indices[:, 1:]
        median_sq = float(np.median(np.square(distances[:, -1])))
        epsilon = max(1e-12, 1e-6 * median_sq)

        estimates: list[float] = []
        dimension = z_np.shape[1]
        identity = np.eye(dimension, dtype=np.float64)
        for i in range(z_np.shape[0]):
            local = z_np[indices[i]].astype(np.float64) - z_np[i].astype(np.float64)
            _, singular, vh = np.linalg.svd(local, full_matrices=False)
            energy = np.square(singular)
            if energy.sum() <= 0:
                continue
            retained = int(np.searchsorted(np.cumsum(energy) / energy.sum(), variance) + 1)
            basis = vh[:retained].T
            tangent_projector = basis @ basis.T
            normal_projector = identity - tangent_projector
            tangent = local @ tangent_projector
            normal = local @ normal_projector
            numerator = 2.0 * np.linalg.norm(normal, axis=1)
            denominator = np.square(np.linalg.norm(tangent, axis=1)) + epsilon
            estimates.extend((numerator / denominator).tolist())
        if not estimates:
            raise RuntimeError("no finite local curvature estimates were produced")
        curvature_values = np.asarray(estimates, dtype=np.float64)
        curvature = float(np.quantile(curvature_values, curvature_quantile))
        curvature_max = float(curvature_values.max())

        rows = np.repeat(np.arange(z_np.shape[0]), neighbors)
        cols = indices.reshape(-1)
        weights = distances.reshape(-1)
        graph = csr_matrix((weights, (rows, cols)), shape=(z_np.shape[0], z_np.shape[0]))
        # Undirected latent k-NN graph: retain an edge present in either direction.
        graph = graph.maximum(graph.T)
        # Exact all-pairs geodesics are inexpensive for citation-scale graphs and
        # turn every target-specific diameter lookup into a small matrix slice.
        all_pairs = None
        if z_np.shape[0] <= 10000:
            all_pairs = dijkstra(graph, directed=False)
        return cls(
            z,
            indices,
            distances,
            graph,
            curvature,
            curvature_max,
            curvature_quantile,
            epsilon,
            all_pairs,
        )

    def geodesic_diameter(self, anchor_indices: Tensor) -> float:
        unique = np.unique(anchor_indices.detach().cpu().numpy().astype(np.int64))
        if self.all_pairs is not None:
            submatrix = self.all_pairs[np.ix_(unique, unique)]
        else:
            distances = dijkstra(self.graph, directed=False, indices=unique)
            submatrix = distances[:, unique]
        finite = submatrix[np.isfinite(submatrix)]
        if finite.size != submatrix.size:
            raise RuntimeError("latent k-NN graph is disconnected for this semantic-anchor set")
        return float(finite.max(initial=0.0))

    def trust_radius(self, anchor_indices: Tensor, target_index: int) -> tuple[float, float, float]:
        diameter = self.geodesic_diameter(anchor_indices)
        geometric_bound = self.curvature * diameter * diameter
        local_scale = float(self.neighbor_distances[target_index, -1])
        reach = 1.0 / max(self.curvature, self.epsilon)
        radius = min(geometric_bound, local_scale, reach)
        return radius, diameter, geometric_bound
