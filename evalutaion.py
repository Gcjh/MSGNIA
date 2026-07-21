import torch
from victim.GCN_demo import evaluate
from oulier_detector.mlpae import MLPAE
import torch.nn.functional as F
from model.atkgen import EdgeSelector
import os
import numpy as np

def OD_defense_target(args, poison_x, ori_x, device, epoch=100):
    poison_x = poison_x.to(device)
    AE = MLPAE(poison_x, poison_x[len(ori_x):], device, epoch)
    save_path = f"./checkpoints/od_defense/{args.dataset}_best_od.pth"
    if os.path.exists(save_path):
        state_dict = torch.load(save_path, map_location=torch.device('cpu'))
        AE.load_state_dict(state_dict)
        AE.to(device)
        AE.eval()
    else :
        if not os.path.exists("./checkpoints/od_defense"):
            os.makedirs("./checkpoints/od_defense")
        AE.fit(save_path)
    rec_score_ori = AE.inference(poison_x)
    poison = rec_score_ori[len(ori_x):]
    # Calculate the threshold for the top 3% largest values in rec_score_ori
    threshold = rec_score_ori[:len(ori_x)].max()
    total = poison.shape[0]
    count = torch.sum(poison > threshold)
    print(poison.max(), threshold, count / total)
    return count / total

#@torch.no_grad()
def evaluate_attack_success(attacker, camouflage_model, data, target_nodes, global_centroids, device, args, victim='gcn', mode='val'):
    """
    评估 ASR (Attack Success Rate)
    """
    attacker.eval()

    success_count_a = 0
    success_count_c = 0
    total_count = len(target_nodes)
    scale_factor = 5.0

    h_all, _ = camouflage_model.encode(data.x, data.adj.to_sparse_csr())

    h_target = h_all[target_nodes]
    local_anchors = attacker.get_local_anchors(h_all, target_nodes, data.edge_index)
    z_inj, _ = attacker(h_target, global_centroids, local_anchors)
    x_inj = camouflage_model.decoder(z_inj)

    if victim == 'gcn':
        save_path = f"./checkpoints/victim_model/{args.dataset}_best_GCN.pth"
        from model.gcn import GCN
        victim_model = GCN(nfeat=data.x.shape[1], nhid=128, nclass=data.y.unique().shape[0]).to(device)
        state_dict = torch.load(save_path, map_location=torch.device('cpu'))
        victim_model.load_state_dict(state_dict)
        victim_model.to(device)
    victim_model.eval()
    out_orig = victim_model(data.x, data.edge_index)
    pred_orig = out_orig.argmax(dim=-1)
    
    poison = torch.cat([data.x, x_inj*scale_factor], dim = 0)
    if mode == 'test':
        cam = OD_defense_target(args, poison.detach(), data.x, device, epoch=100)
    asr_set = torch.zeros(data.x.shape[0])
    csr_set = torch.zeros(data.x.shape[0])
    count = 0
    from tqdm import tqdm
    for t_idx in tqdm(target_nodes, total=len(target_nodes)):
        t_idx_tensor = torch.tensor([t_idx], device=device)
        h_target = h_all[t_idx_tensor]

        local_anchors = attacker.get_local_anchors(h_all, t_idx_tensor, data.edge_index)
        z_inj, _, = attacker(h_target, global_centroids, local_anchors)
        x_inj = camouflage_model.decoder(z_inj)

        x_inj = x_inj * scale_factor
        
        nodes = [t_idx_tensor.item()]
        neighbors = data.edge_index[1, data.edge_index[0] == t_idx_tensor]
        nodes.extend(neighbors.tolist())
        cands = list(set(nodes))

        Edge = EdgeSelector(max_degree=1, num_cands=len(cands), alpha=1, beta=0.5)
        #adj_probs = Edge(z_inj, t_idx_tensor, data.edge_index, h_all, global_centroids, h_target)
        #pivot_idx = cands[adj_probs.argmax()]
        pivot_idx = t_idx_tensor

        new_node_idx = data.num_nodes
        new_edge = torch.tensor([[new_node_idx, pivot_idx], [pivot_idx, new_node_idx]], device=device)

        x_attacked = torch.cat([data.x, x_inj], dim=0)
        edge_index_attacked = torch.cat([data.edge_index, new_edge], dim=1)

        '''print(f"DEBUG: Real Data Max={data.x.max().item()}, Mean={data.x.mean().item()}")
        input()
        print(f"DEBUG: x_target Max={data.x[t_idx_tensor].max().item():.4f}, Min={data.x[t_idx_tensor].min().item():.4f}, Mean={data.x[t_idx_tensor].mean().item():.4f}")
        input()
        print(f"DEBUG: x_inj Max={x_inj.max().item():.4f}, Min={x_inj.min().item():.4f}, Mean={x_inj.mean().item():.4f}")
        input()
        if count == 0:
            print(f"DEBUG: x_inj Max={x_inj.max().item():.4f}, Min={x_inj.min().item():.4f}, Mean={x_inj.mean().item():.4f}")
            count = 1
        '''

        out_attacked = victim_model(x_attacked, edge_index_attacked)
        pred_attacked = out_attacked[t_idx].argmax(dim=-1)
        if pred_attacked != pred_orig[t_idx]:
            success_count_a += 1

        if pred_attacked != data.y[t_idx]:
            success_count_c += 1

        for idx in cands:
            pred_attacked = out_attacked[idx].argmax(dim=-1)
            if pred_attacked != pred_orig[idx] and idx in target_nodes:
                asr_set[idx] = 1

            if pred_attacked != data.y[idx] and idx in target_nodes:
                csr_set[idx] = 1

    asr = asr_set.sum().item() / total_count
    mcr = csr_set.sum().item() / total_count
    if mode == 'test':
        return asr, mcr, cam
    return asr, mcr

# target_test_nodes = data.test_mask.nonzero().squeeze()
# test_asr = evaluate_attack_success(attacker, camouflage_model, victim_model, data, target_test_nodes, device, args)
# print(f"Final Test ASR: {test_asr * 100:.2f}%")