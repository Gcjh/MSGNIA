# coding: utf-8
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import scatter_softmax, scatter_max, scatter_mean
import math


class SimpleAttention(nn.Module):
    def __init__(self, input_dim, hidden_dim=128):
        super(SimpleAttention, self).__init__()

        self.W_q = nn.Linear(input_dim, hidden_dim)
        self.W_k = nn.Linear(input_dim, hidden_dim)
    
        self.scale = 1.0 / math.sqrt(hidden_dim)

        #self.act = nn.LeakyReLU(0.2)
        self.act = nn.ELU()

    def forward(self, h_target, all_anchors):
        Q = self.act(self.W_q(h_target)).unsqueeze(1)
        
        # [B, K+2, D] -> [B, K+2, Hidden]
        K_mat = self.act(self.W_k(all_anchors))

        # Q: [B, 1, H]
        # K_mat.transpose: [B, H, K+2]
        # MatMul -> [B, 1, K+2]
        attention_scores = torch.bmm(Q, K_mat.transpose(1, 2)) * self.scale
        
        # [B, 1, K+2] -> [B, K+2]
        logits = attention_scores.squeeze(1)

        return logits

class ConvexNavigator(nn.Module):
    def __init__(self, input_dim, num_global_anchors, hidden_dim=128, max_degree = 1):
        super(ConvexNavigator, self).__init__()
        
        self.num_total_anchors = num_global_anchors + 2

        self.attribute = SimpleAttention(input_dim, hidden_dim)
        
        self.refiner = nn.Sequential(
            nn.Linear(input_dim + input_dim, hidden_dim), # Input: [Target, z_base]
            #nn.LeakyReLU(0.2),
            nn.ELU(),
            nn.Linear(hidden_dim, input_dim)
        )
        self.curvature = 1.5

        #self.edge = edgeNet(input_dim, hidden_dim, max_degree)


    def get_local_anchors(self, h_all, target_nodes, edge_index):
        h_self = h_all[target_nodes] # [Batch, Dim]
        
 
        row, col = edge_index

        h_neigh_mean_all = scatter_mean(h_all[col], row, dim=0, dim_size=h_all.size(0))

        h_neigh_mean = h_neigh_mean_all[target_nodes] # [Batch, Dim]
        

        local_anchors = torch.stack([h_self, h_neigh_mean], dim=1)
        return local_anchors

    def forward(self, h_target, global_centroids, local_anchors):

        batch_size = h_target.size(0)
        
        global_centroids_exp = global_centroids.unsqueeze(0).expand(batch_size, -1, -1)
        all_anchors = torch.cat([global_centroids_exp, local_anchors], dim=1)
        
        logits = self.attribute(h_target, all_anchors) # [Batch, K+2]

        #logits = self.net(h_target)
        
        weights = torch.softmax(logits / 0.2, dim=-1) # [Batch, K+2]
        z_base = torch.sum(weights.unsqueeze(-1) * all_anchors, dim=1)

        refine_in = torch.cat([h_target, z_base], dim=-1)
        delta_raw = self.refiner(refine_in)
        delta_norm = torch.norm(delta_raw, p=2, dim=-1, keepdim=True)
        
        delta = delta_raw * (self.curvature / torch.max(delta_norm, torch.tensor(1e-6, device=delta_raw.device)))

        z_final = z_base + delta # [B, D] 

        #adj_probs = self.edge(z_final, target_idx, edge_index, h_all)
        
        return z_final, all_anchors
    
    def compute_logistic_contrastive_loss(self, z_inj, h_target, centroids, temperature=0.9):
        """
        Logistic Contrastive Projection Loss (Convex)
        理论保证：严格凸函数，无局部最优。
        """
        num = h_target.shape[0]
        #with torch.no_grad():
        dists = torch.norm(h_target.unsqueeze(1) - centroids.unsqueeze(0), p=2, dim=-1) # [N, K]
        far_idx = torch.argmax(dists, dim=-1)
        c_pos = centroids[torch.arange(num), far_idx[0]]
        
        near_idx = torch.argmin(dists, dim=-1)
        c_neg = centroids[torch.arange(num), near_idx[0]]
        
        w_vec = F.normalize(c_pos - c_neg, p=2, dim=-1)        
        #w_vec_list = F.normalize(c_pos.unsqueeze(1) - centroids, p=2, dim=-1)

        z_mid = (c_pos + c_neg) / 2.0
        #z_mid_list = (c_pos.unsqueeze(1) + centroids) / 2.0
        
        z_inj_list = z_inj.unsqueeze(1).expand(-1, centroids.shape[1], -1)

        projection = torch.sum((z_inj - z_mid) * w_vec, dim=-1)

        loss = F.softplus(-temperature * projection).mean()
        
        return loss
    


class EdgeSelector(nn.Module):
    def __init__(self, max_degree=5, num_cands = 5, alpha=1.0, beta=0.5):

        super().__init__()
        self.max_degree = max_degree
        self.num_cands = num_cands
        self.alpha = alpha
        self.beta = beta

    def get_candidates(self, target_idx, edge_index, h_all):

        batch_size = target_idx.size(0)
        device = h_all.device
        
        # 初始化 tensor
        cand_feats = torch.zeros(batch_size, self.num_cands, h_all.size(1), device=device)
        cand_mask = torch.zeros(batch_size, self.num_cands, dtype=torch.bool, device=device)
        
        for i, t_node in enumerate(target_idx):

            nodes = [t_node.item()]
            
            neighbors = edge_index[1, edge_index[0] == t_node]
            nodes.extend(neighbors.tolist())
            nodes = list(set(nodes)) 
            if len(nodes) > self.num_cands:
                nodes = nodes[:self.num_cands]

            current_node_indices = torch.tensor(nodes, device=device)
            feat_len = len(nodes)
            cand_feats[i, :feat_len, :] = h_all[current_node_indices]
            cand_mask[i, :feat_len] = True
            
        return cand_feats, cand_mask
    
    def normalize_score(self, score_tensor, mask):
            """
            将分数映射到 [0, 1] 区间
            处理 mask 以防止 padding 的 0 值干扰 min/max 计算
            """            
            if mask is not None:

                score_masked = score_tensor.masked_fill(~mask, -1e9)
                max_val = score_masked.max(dim=1, keepdim=True)[0]
                
                score_masked_min = score_tensor.masked_fill(~mask, 1e9)
                min_val = score_masked_min.min(dim=1, keepdim=True)[0]
            else:
                max_val = score_tensor.max(dim=1, keepdim=True)[0]
                min_val = score_tensor.min(dim=1, keepdim=True)[0]
            
            denominator = max_val - min_val + 1e-6
            
            norm_score = (score_tensor - min_val) / denominator
            return norm_score

    def forward(self, z_final, target_idx, edge_index, h_all, global_centroids, h_target):
        # candidate_features: [B, N_cands, D]
        # candidate_mask: [B, N_cands]
        candidate_features, candidate_mask = self.get_candidates(target_idx, edge_index, h_all)
        
        c_src = h_target # [B, D]
        dists = torch.cdist(c_src.unsqueeze(1), global_centroids.unsqueeze(0)).squeeze(1) # [B, K]
        target_class_idx = torch.argmax(dists, dim=1) # [B]
        c_atk = global_centroids[target_class_idx] # [B, D]
        
        w = c_atk - c_src
        w = F.normalize(w, p=2, dim=1)
        
        # z_final.unsqueeze(1): [B, 1, D]
        s_vul = torch.sum(candidate_features * w.unsqueeze(1), dim=-1)
        s_sim = F.cosine_similarity(candidate_features, z_final.unsqueeze(1), dim=-1)
        s_vul_norm = self.normalize_score(s_vul, candidate_mask)
        s_sim_norm = self.normalize_score(s_sim, candidate_mask)

        scores = self.alpha * s_vul_norm  + self.beta * s_sim_norm
        if candidate_mask is not None:
            scores = scores.masked_fill(~candidate_mask, -1e9)

        k = min(self.max_degree, candidate_features.size(1))
        _, indices = torch.topk(scores, k=k)
        
        adj_probs = torch.zeros_like(scores)
        adj_probs.scatter_(1, indices, 1.0)
        
        return adj_probs