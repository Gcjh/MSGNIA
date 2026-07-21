# coding: utf-8
import torch
import os
from datetime import datetime
from tqdm import tqdm
from utils import *
from model.vgae import GraphVAE
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
import numpy as np

def camouflage_train(data, device, args, verbose=False):
    
    load=args.cload,
    epochs=args.cepochs
    lr=args.clr
    weight_decay=args.cwd

    idx = data.idx_train
    x = data.x
    adj = data.train_adj.to_sparse_csr()
    
    input_dim = data.nfeat
    hidden_dim = args.hidden_dim
    latent_dim = args.latent_dim

    model = GraphVAE(input_dim=input_dim, hidden_dim=hidden_dim, latent_dim=latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    base_dir = "./checkpoints/camouflage_space/"
    if not os.path.exists(base_dir):
        os.makedirs(base_dir)
    if load:
        timestamp = f"{args.dataset}_best_vgae_latent_{args.latent_dim}.pth"
        save_path = os.path.join(base_dir, timestamp)
        if os.path.exists(save_path):
            print(f"Loading from existed file {save_path} ...")
            state_dict = torch.load(save_path, map_location=torch.device('cpu'))
            model.load_state_dict(state_dict)
            model.to(device)
            model.eval()
            return model
        else :
            print(f"No existed file found in {save_path}, training from scratch ...")
     
    timestamp = f"{args.dataset}_best_vgae_latent_{args.latent_dim}.pth"
    save_path = os.path.join(base_dir, f"{timestamp}")
    best_loss = float('inf')

    for epoch in tqdm(range(epochs)):
        model.train()
        optimizer.zero_grad()
        x_hat, _, mu, logvar = model(x, adj)
        loss,_,_ = model.loss_function(x[idx], x_hat[idx], mu[idx], logvar[idx], kl_weight=0.01)
        loss.backward()
        optimizer.step()
        if verbose and epoch % 50 == 0:
            print('Epoch {}, reconstruction loss: {}'.format(epoch, loss.item()))
        if loss.item() < best_loss:
            best_loss = loss.item()
            torch.save(model.cpu().state_dict(), save_path)
            model.to(device)

    state_dict = torch.load(save_path, map_location=torch.device('cpu'))
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    #with torch.no_grad():
    #    x_camouflage = model.decoder(model.reparameterize(*model.encode(x, adj)))

    return model

@torch.no_grad()
def visualize_manifold_and_centroids(camouflage_model, data, k=20, device='cuda'):
    camouflage_model.eval()
    
    h_mu, _ = camouflage_model.encode(data.x.to(device), data.train_adj.to_sparse_csr().to(device))
    h_mu_np = h_mu.cpu().numpy()
    
    kmeans = KMeans(n_init=10, n_clusters=k, random_state=42)
    cluster_labels = kmeans.fit_predict(h_mu_np[data.idx_train.cpu().numpy()])
    centroids_np = kmeans.cluster_centers_
    cluster_labels = kmeans.fit_predict(h_mu_np)

    all_points = np.vstack([h_mu_np, centroids_np])
    tsne = TSNE(n_components=2, random_state=42)
    all_2d = tsne.fit_transform(all_points)
    
    nodes_2d = all_2d[:-k]
    centroids_2d = all_2d[-k:]
    

    plt.figure(figsize=(10, 8))
    plt.scatter(nodes_2d[:, 0], nodes_2d[:, 1], c=cluster_labels, 
                cmap='tab20', s=10, alpha=0.3, label='Nodes in Manifold')
    plt.scatter(centroids_2d[:, 0], centroids_2d[:, 1], c='red', 
                marker='*', s=200, edgecolors='black', label='Search Centroids')
    
    plt.title(f"Latent Manifold Search Space (K={k})")
    plt.legend()
    #plt.show()
    plt.savefig(f"camouflage_k{k}.png", dpi=300, bbox_inches='tight')
    
    return torch.tensor(centroids_np, dtype=torch.float, device=device)

# centroids = visualize_manifold_and_centroids(camouflage_model, data, k=20)