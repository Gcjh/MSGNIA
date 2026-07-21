import torch
import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from scipy.spatial import ConvexHull

def farthest_point_sampling(tensor, n_points, init_idx=0):
    device = tensor.device
    num_samples = tensor.shape[0]

    centroids_idx = torch.zeros(n_points, dtype=torch.long, device=device)

    distance = torch.ones(num_samples, device=device) * 1e10

    feature_center = tensor.mean(dim=0, keepdim=True)
    
    dist_to_center = torch.sum((tensor - feature_center) ** 2, dim=-1)
    

    init_idx = torch.argmin(dist_to_center).item()
    farthest = init_idx
    
    for i in range(n_points+1):
        if i > 0:
            centroids_idx[i-1] = farthest
        centroid = tensor[farthest, :].view(1, -1)

        dist = torch.sum((tensor - centroid) ** 2, -1)

        mask = dist < distance
        distance[mask] = dist[mask]
        
        farthest = torch.max(distance, -1)[1]
        
    return centroids_idx

@torch.no_grad()
def get_manifold_anchors(encoder, data, k_dense=20, k_edge=10, device='cuda', vis=False):
    encoder.eval()
    h_all, _ = encoder.encode(data.x.to(device), data.train_adj.to_sparse_csr().to(device))

    print(f"Extracting {k_dense} dense central points...")
    h_np = h_all[data.idx_train.cpu().numpy()].cpu().numpy()
    kmeans = KMeans(n_init=10, n_clusters=k_dense, random_state=42)
    kmeans.fit(h_np)
    dense_centroids = torch.tensor(kmeans.cluster_centers_, device=device)
    
    print(f"Extracting {k_edge} FPS points...")
    edge_indices = farthest_point_sampling(h_all, k_edge)
    edge_centroids = h_all[edge_indices]

    global_centroids = torch.cat([dense_centroids, edge_centroids], dim=0)
    print(f"Anchor Extraction Completed: {global_centroids.size(0)} (Dense: {k_dense}, Edge: {k_edge})")
    
    if vis == True:
        print("t-SNE Visualization...")
        tsne = TSNE(n_components=2, random_state=42)
        combined_data = np.vstack([h_np, dense_centroids.cpu().numpy(), edge_centroids.cpu().numpy()])
        combined_2d = tsne.fit_transform(combined_data)

        n_nodes = h_np.shape[0]
        n_dense = dense_centroids.shape[0]
        
        h_2d = combined_2d[:n_nodes]
        dense_2d = combined_2d[n_nodes : n_nodes + n_dense]
        edge_2d = combined_2d[n_nodes + n_dense :]
        
        plt.figure(figsize=(12, 10))
        
        plt.scatter(h_2d[:, 0], h_2d[:, 1], c='lightsteelblue', s=10, alpha=0.5, label='Manifold Data Points')
        
        all_anchors_2d = np.vstack([dense_2d, edge_2d])
        try:
            hull = ConvexHull(all_anchors_2d)
            for simplex in hull.simplices:
                plt.plot(all_anchors_2d[simplex, 0], all_anchors_2d[simplex, 1], 'k--', alpha=0.3, lw=1)
            plt.plot([], [], 'k--', alpha=0.3, label='Convex Hull of Anchors') # 仅用于 Legend
        except:
            pass 

        plt.scatter(dense_2d[:, 0], dense_2d[:, 1], c='red', marker='*', s=300, 
                    edgecolors='white', linewidth=1.5, label=f'Dense Centroids (K={k_dense})')
        
        plt.scatter(edge_2d[:, 0], edge_2d[:, 1], c='orange', marker='D', s=150, 
                    edgecolors='black', linewidth=1.5, label=f'Edge Anchors (FPS, K={k_edge})')

        plt.title("Effectiveness Check: Manifold Coverage by Anchors", fontsize=16)
        plt.legend(loc='best', fontsize=12)
        plt.grid(True, linestyle=':', alpha=0.6)
        plt.tight_layout()
        plt.savefig(f"camouflage_k{k_dense+k_edge}.png", dpi=300, bbox_inches='tight')

    return global_centroids