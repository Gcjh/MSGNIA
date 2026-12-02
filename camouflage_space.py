from __future__ import annotations
import time
import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra, minimum_spanning_tree
from msgnia.geometry import ManifoldGeometry

@torch.no_grad()
def exact_knn(z: torch.Tensor, neighbors: int, batch_size: int):
    """Exact Euclidean KNN using bounded GPU matrix blocks."""
    norms = z.square().sum(1)
    all_indices = []
    all_distances = []
    started = time.perf_counter()
    for start in range(0, z.size(0), batch_size):
        stop = min(z.size(0), start + batch_size)
        squared = (
            norms[start:stop].unsqueeze(1) + norms.unsqueeze(0)
            - 2.0 * (z[start:stop] @ z.t())
        ).clamp_min_(0)
        local = torch.arange(stop - start, device=z.device)
        squared[local, local + start] = torch.inf
        values, indices = squared.topk(neighbors + 1, largest=False, sorted=True)
        all_indices.append(indices[:, :neighbors].cpu())
        all_distances.append(values[:, :neighbors].sqrt().cpu())
        if stop == z.size(0) or stop % (batch_size * 20) == 0:
            elapsed = time.perf_counter() - started
            eta = elapsed / stop * (z.size(0) - stop)
            print(f'[GEOMETRY:KNN] {stop}/{z.size(0)} elapsed={elapsed:.1f}s eta={eta:.1f}s', flush=True)
    return torch.cat(all_indices).numpy(), torch.cat(all_distances).numpy()


@torch.no_grad()
def curvature_estimate(z: torch.Tensor, indices: np.ndarray, epsilon: float, variance: float = 0.95):
    values = []
    index_tensor = torch.from_numpy(indices).to(z.device)
    identity = torch.eye(z.size(1), device=z.device, dtype=torch.float64)
    started = time.perf_counter()
    batch_size = 512
    for start in range(0, z.size(0), batch_size):
        stop = min(z.size(0), start + batch_size)
        local = (z[index_tensor[start:stop]] - z[start:stop].unsqueeze(1)).double()
        _, singular, vh = torch.linalg.svd(local, full_matrices=False)
        energy = singular.square()
        valid = energy.sum(1).gt(0)
        cumulative = energy.cumsum(1) / energy.sum(1, keepdim=True).clamp_min(1e-30)
        retained = cumulative.lt(variance).sum(1) + 1
        component = torch.arange(vh.size(1), device=z.device).unsqueeze(0)
        keep = component.lt(retained.unsqueeze(1)).to(vh.dtype)
        kept_vh = vh * keep.unsqueeze(2)
        projector = kept_vh.transpose(1, 2) @ kept_vh
        tangent = local @ projector
        normal = local @ (identity.unsqueeze(0) - projector)
        estimate = 2.0 * normal.norm(dim=2) / (tangent.norm(dim=2).square() + epsilon)
        if valid.any():
            values.append(estimate[valid].float().cpu().reshape(-1))
        if stop == z.size(0) or stop % (batch_size * 20) == 0:
            elapsed = time.perf_counter() - started
            eta = elapsed / stop * (z.size(0) - stop)
            print(f'[GEOMETRY:CURVATURE] {stop}/{z.size(0)} elapsed={elapsed:.1f}s eta={eta:.1f}s', flush=True)
    return torch.cat(values).numpy()


@torch.no_grad()
def connect_knn_components(graph, z: torch.Tensor):
    count, labels = connected_components(graph, directed=False)
    if count == 1:
        return graph, {'initial_components': 1, 'connectivity_repair_edges': []}
    labels_tensor = torch.from_numpy(labels).to(z.device)
    centroids = torch.stack([z[labels_tensor.eq(component)].mean(0) for component in range(count)])
    centroid_distance = torch.cdist(centroids, centroids).cpu().numpy()
    tree = minimum_spanning_tree(centroid_distance).tocoo()
    repair = []
    for component_a, component_b in zip(tree.row.tolist(), tree.col.tolist()):
        nodes_a = torch.where(labels_tensor.eq(component_a))[0]
        nodes_b = torch.where(labels_tensor.eq(component_b))[0]
        if nodes_a.numel() > nodes_b.numel():
            nodes_a, nodes_b = nodes_b, nodes_a
        best_value = torch.tensor(torch.inf, device=z.device)
        best_a = best_b = 0
        for start in range(0, nodes_a.numel(), 512):
            block = nodes_a[start:start + 512]
            distance = torch.cdist(z[block], z[nodes_b])
            value, flat = distance.reshape(-1).min(0)
            if value < best_value:
                best_value = value
                local_a = int(flat // nodes_b.numel())
                local_b = int(flat % nodes_b.numel())
                best_a = int(block[local_a])
                best_b = int(nodes_b[local_b])
        weight = max(float(best_value), 1e-12)
        repair.append((best_a, best_b, weight))
    mutable = graph.tolil(copy=True)
    for node_a, node_b, weight in repair:
        mutable[node_a, node_b] = weight
        mutable[node_b, node_a] = weight
    repaired = mutable.tocsr()
    final_count = connected_components(repaired, directed=False, return_labels=False)
    if final_count != 1:
        raise RuntimeError(f'latent connectivity repair failed: {final_count} components')
    print(f'[GEOMETRY:CONNECT] components={count} repair_edges={len(repair)}', flush=True)
    return repaired, {
        'initial_components': int(count),
        'connectivity_repair_edges': repair,
    }


def fit_geometry(z: torch.Tensor, neighbors: int, quantile: float, knn_batch_size: int):
    indices, distances = exact_knn(z, neighbors, knn_batch_size)
    median_sq = float(np.median(np.square(distances[:, -1])))
    epsilon = max(1e-12, 1e-6 * median_sq)
    estimates = curvature_estimate(z, indices, epsilon)
    curvature = float(np.quantile(estimates, quantile))
    curvature_max = float(estimates.max())
    rows = np.repeat(np.arange(z.size(0)), neighbors)
    graph = csr_matrix(
        (distances.reshape(-1), (rows, indices.reshape(-1))),
        shape=(z.size(0), z.size(0)),
    )
    graph = graph.maximum(graph.T)
    graph, connectivity = connect_knn_components(graph, z)
    geometry = ManifoldGeometry(
        z=z, neighbor_indices=indices, neighbor_distances=distances,
        graph=graph, curvature=curvature, curvature_max=curvature_max,
        curvature_quantile=quantile, epsilon=epsilon, all_pairs=None,
    )
    return geometry, connectivity


@torch.no_grad()
def neighbor_means(z: torch.Tensor, x: torch.Tensor, edge_index: torch.Tensor):
    row, col = edge_index
    values = torch.ones(row.numel(), device=z.device, dtype=z.dtype)
    adjacency = torch.sparse_coo_tensor(
        torch.stack((row, col)), values, (z.size(0), z.size(0))
    ).coalesce()
    raw_counts = torch.sparse.sum(adjacency, dim=1).to_dense()
    counts = raw_counts.clamp_min(1).unsqueeze(1)
    mean_z = torch.sparse.mm(adjacency, z) / counts
    mean_x = torch.sparse.mm(adjacency, x) / counts
    isolated = raw_counts.eq(0)
    mean_z[isolated] = z[isolated]
    mean_x[isolated] = x[isolated]
    return mean_z, mean_x


@torch.no_grad()
def nearest_rows(queries: torch.Tensor, rows: torch.Tensor, batch_size: int):
    row_norm = rows.square().sum(1)
    output = []
    started = time.perf_counter()
    for start in range(0, queries.size(0), batch_size):
        stop = min(queries.size(0), start + batch_size)
        distances = (
            queries[start:stop].square().sum(1, keepdim=True)
            + row_norm.unsqueeze(0) - 2.0 * queries[start:stop] @ rows.t()
        )
        output.append(distances.argmin(1).cpu())
        if stop == queries.size(0) or stop % (batch_size * 20) == 0:
            elapsed = time.perf_counter() - started
            eta = elapsed / stop * (queries.size(0) - stop)
            print(f'[ANCHOR:NEAREST] {stop}/{queries.size(0)} elapsed={elapsed:.1f}s eta={eta:.1f}s', flush=True)
    return torch.cat(output).to(rows.device)


def exact_radii(geometry: ManifoldGeometry, bank, neighbor_anchor: torch.Tensor):
    """Compute exact radii; landmark lower bounds certify the scalable cases."""
    global_indices = bank.global_indices.detach().cpu().numpy().astype(np.int64)
    print(f'[GEOMETRY:LANDMARKS] dijkstra sources={len(global_indices)}', flush=True)
    landmarks = dijkstra(geometry.graph, directed=False, indices=global_indices)
    if not np.isfinite(landmarks).all():
        raise RuntimeError('latent k-NN graph is disconnected')
    global_diameter = float(landmarks[:, global_indices].max(initial=0.0))
    targets = np.arange(geometry.z.size(0), dtype=np.int64)
    near = neighbor_anchor.detach().cpu().numpy().astype(np.int64)
    lower = np.maximum(global_diameter, landmarks[:, targets].max(axis=0))
    lower = np.maximum(lower, landmarks[:, near].max(axis=0))
    local_scale = geometry.neighbor_distances[:, -1]
    reach = 1.0 / max(geometry.curvature, geometry.epsilon)
    other_bound = np.minimum(local_scale, reach)
    certified = geometry.curvature * np.square(lower) >= other_bound
    diameter = lower.copy()
    unresolved = np.flatnonzero(~certified)
    print(f'[GEOMETRY:RADIUS] certified={int(certified.sum())}/{len(certified)} unresolved={len(unresolved)}', flush=True)
    for position, target in enumerate(unresolved.tolist()):
        semantic = np.unique(np.concatenate((global_indices, [target, near[target]])))
        distances = dijkstra(geometry.graph, directed=False, indices=semantic)[:, semantic]
        if not np.isfinite(distances).all():
            raise RuntimeError(f'disconnected semantic set for target {target}')
        diameter[target] = distances.max(initial=0.0)
        if (position + 1) % 100 == 0:
            print(f'[GEOMETRY:RADIUS:EXACT] {position + 1}/{len(unresolved)}', flush=True)
    geometric = geometry.curvature * np.square(diameter)
    tau = np.minimum(np.minimum(geometric, local_scale), reach)
    return (
        torch.from_numpy(tau).to(geometry.z.device, dtype=geometry.z.dtype),
        torch.from_numpy(diameter).to(geometry.z.device, dtype=geometry.z.dtype),
        torch.from_numpy(geometric).to(geometry.z.device, dtype=geometry.z.dtype),
        int(certified.sum()),
    )
