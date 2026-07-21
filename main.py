# coding: utf-8
from argument import parse_args
from utils import *
import torch
import torch_geometric.transforms as T
from torch_geometric.datasets import Planetoid,Reddit2,Flickr
from camouflage_space import camouflage_train, visualize_manifold_and_centroids
from anchor_extraction import *
from attack import target_attack_baseline

import warnings
warnings.filterwarnings("ignore", message=".*Sparse CSR tensor support.*")

def main():
    args = parse_args()
    args.cuda =  not args.no_cuda and torch.cuda.is_available()
    device = torch.device(('cuda:{}' if torch.cuda.is_available() else 'cpu').format(args.device_id))
    seed = args.seed
    seed_setup(seed)
    print(args)

    ### load Dataset
    transform = T.Compose([T.NormalizeFeatures()])

    data_root = args.root
    if(args.dataset == 'Flickr'):
        dataset = Flickr(root=data_root+'Flickr/', transform=transform)
    elif(args.dataset == 'Reddit2'):
        dataset = Reddit2(root=data_root+'Reddit2/', transform=transform)
    else:
        dataset = Planetoid(root=data_root, name=args.dataset, transform=transform)

    data = dataset[0].to(device)
    data = save_largest_connected_graph(data, device)
    data, idx_train, idx_val, idx_test = cluster_subgraph_split(
        data, device, args.train, args.val, args.test, args.seed)

    camouflage_model = camouflage_train(data, device, args, verbose=True) #### 0.1 train

    base_dir = "./checkpoints/anchors/"
    if not os.path.exists(base_dir):
        os.makedirs(base_dir)
    base_path = f"{args.dataset}_centroids_{seed}_dense_{args.k_dense}_edge_{args.k_edge}_latent_{args.latent_dim}.pt"
    save_path = os.path.join(base_dir, base_path)
    if os.path.exists(save_path):
        global_centroids = torch.load(save_path).to(device)
    else:
        global_centroids = get_manifold_anchors(camouflage_model, data, k_dense=args.k_dense, k_edge=args.k_edge, device=device, vis=False)
        centroids = global_centroids.detach().cpu()
        torch.save(centroids, save_path)
    
    target_attack_baseline(data, device, args, camouflage_model, global_centroids, edge_budge=args.edge_budge, node_budge=args.node_budge)

if __name__ == "__main__":
    main()