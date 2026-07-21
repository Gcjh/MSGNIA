# coding: utf-8
import random
import os
import torch
import torch.nn.functional as F
from torch_geometric.utils import to_undirected, add_self_loops
import numpy as np
from collections import OrderedDict
from sklearn.preprocessing import OneHotEncoder
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from torch_scatter import scatter_add, scatter_mean, scatter_max, scatter, scatter_std
from torch_geometric.utils import k_hop_subgraph, degree, subgraph
from collections import deque

def seed_setup(s):
    ### s == seed
    random.seed(s)
    np.random.seed(s)
    if torch.cuda.is_available():
        torch.manual_seed(s)
        torch.cuda.manual_seed(s)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8' 
        torch.use_deterministic_algorithms(True, warn_only=True)

def accuracy(output, labels):
    if not hasattr(labels, '__len__'):
        labels = [labels]
    if type(labels) is not torch.Tensor:
        labels = torch.LongTensor(labels)
    preds = output.max(1)[1].type_as(labels)
    correct = preds.eq(labels).double()
    correct = correct.sum()
    return correct / len(labels)

def worst_case_class(logp, labels):
    logits_np = logp.detach().cpu().numpy()
    labels_np = labels.detach().cpu().numpy()
    max_indx = logits_np.argmax(1)
    for i, indx in enumerate(max_indx):
        logits_np[i][indx] = np.nan
        logits_np[i][labels_np[i]] = np.nan
    second_max_indx = np.nanargmax(logits_np, axis=1)

    return second_max_indx

def global_split(data, device, train_ratio, val_ratio, test_ratio, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    num_nodes = data.num_nodes
    indices = torch.randperm(num_nodes)
    
    train_end = int(train_ratio * num_nodes)
    val_end = int((train_ratio + val_ratio) * num_nodes)
    
    idx_train = indices[:train_end]
    idx_val = indices[train_end:val_end]
    idx_test = indices[val_end:]
    
    data = data.to(device)
    idx_train = idx_train.to(device)
    idx_val = idx_val.to(device)
    idx_test = idx_test.to(device)

    data.idx_train = idx_train
    data.idx_val = idx_val
    data.idx_test = idx_test

    for key in ['train_mask', 'val_mask', 'test_mask']:
        if hasattr(data, key):
            delattr(data, key)
    
    print("Training Set Num:{}, Val Set Num:{}, Test Set Num:{}".format(idx_train.shape[0], idx_val.shape[0], idx_test.shape[0]))

    edge_index = data.edge_index.clone()

    train_mask_vec = torch.zeros(num_nodes, dtype=torch.bool, device=device)
    train_mask_vec[idx_train] = True
    val_mask_vec = train_mask_vec.clone()
    val_mask_vec[idx_val] = True

    train_edge_mask = train_mask_vec[edge_index[0]] & train_mask_vec[edge_index[1]]
    train_edge_index = edge_index[:, train_edge_mask]
    val_edge_mask = val_mask_vec[edge_index[0]] & val_mask_vec[edge_index[1]]
    val_edge_index = edge_index[:, val_edge_mask]

    trian_adj = create_scipy_csr_from_edge_index(train_edge_index, (data.num_nodes, data.num_nodes))
    trian_adj  = sparse_mx_to_torch_sparse_coo_tensor(trian_adj).to(device)

    val_adj = create_scipy_csr_from_edge_index(val_edge_index, (data.num_nodes, data.num_nodes))
    val_adj  = sparse_mx_to_torch_sparse_coo_tensor(val_adj).to(device)

    data.train_edge_index = train_edge_index
    data.val_edge_index = val_edge_index
    data.train_adj = trian_adj
    data.val_adj = val_adj
    
    return data, idx_train, idx_val, idx_test


def cluster_subgraph_split(data, device, train_ratio, val_ratio, test_ratio, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    num_nodes = data.num_nodes
    num_train = int(train_ratio * num_nodes)
    num_val = int(val_ratio * num_nodes)
    
    adj_list = [[] for _ in range(num_nodes)]
    edge_index_np = data.edge_index.cpu().numpy()
    for i in range(edge_index_np.shape[1]):
        u, v = edge_index_np[0, i], edge_index_np[1, i]
        adj_list[u].append(v)

    train_indices = set()
    remaining_nodes = set(range(num_nodes))
    
    while len(train_indices) < num_train and remaining_nodes:
        seed_node = np.random.choice(list(remaining_nodes))
        queue = deque([seed_node])
        
        while queue and len(train_indices) < num_train:
            curr = queue.popleft()
            if curr not in train_indices:
                train_indices.add(curr)
                remaining_nodes.discard(curr)
                neighbors = adj_list[curr]
                np.random.shuffle(neighbors) 
                for n in neighbors:
                    if n not in train_indices:
                        queue.append(n)
    
    idx_train = torch.tensor(list(train_indices), dtype=torch.long)
    
    leftover_nodes = list(remaining_nodes)
    np.random.shuffle(leftover_nodes)
    
    idx_val = torch.tensor(leftover_nodes[:num_val], dtype=torch.long)
    idx_test = torch.tensor(leftover_nodes[num_val:], dtype=torch.long)

    data = data.to(device)
    idx_train, idx_val, idx_test = idx_train.to(device), idx_val.to(device), idx_test.to(device)

    for key in ['train_mask', 'val_mask', 'test_mask']:
        if hasattr(data, key):
            delattr(data, key)
    
    print("Training Set Num:{}, Val Set Num:{}, Test Set Num:{}".format(idx_train.shape[0], idx_val.shape[0], idx_test.shape[0]))

    train_edge_index, _ = subgraph(idx_train, data.edge_index, relabel_nodes=False)
    val_nodes = torch.cat([idx_train, idx_val])
    val_edge_index, _ = subgraph(val_nodes, data.edge_index, relabel_nodes=False)

    data.train_adj = sparse_mx_to_torch_sparse_coo_tensor(
        create_scipy_csr_from_edge_index(train_edge_index, (num_nodes, num_nodes))
    ).to(device)
    
    data.val_adj = sparse_mx_to_torch_sparse_coo_tensor(
        create_scipy_csr_from_edge_index(val_edge_index, (num_nodes, num_nodes))
    ).to(device)

    data.idx_train, data.idx_val, data.idx_test = idx_train, idx_val, idx_test
    data.train_edge_index = train_edge_index
    data.val_edge_index = val_edge_index

    return data, idx_train, idx_val, idx_test

def create_scipy_csr_from_edge_index(edge_index, shape=(3327, 3327), dtype=np.float32):

    edge_index_np = edge_index.cpu().numpy()
    rows = edge_index_np[0]
    cols = edge_index_np[1]
    
    coo_matrix = sp.coo_matrix(
        (np.ones(len(rows), dtype=dtype), (rows, cols)),
        shape=shape,
        dtype=dtype
    )
    csr_matrix = coo_matrix.tocsr()
    return csr_matrix

def sparse_mx_to_torch_sparse_coo_tensor(sparse_mx):
    """Convert a scipy sparse matrix to a torch sparse tensor."""
    sparse_mx = sparse_mx.tocoo().astype(np.float32)
    indices = torch.from_numpy(
        np.vstack((sparse_mx.row, sparse_mx.col)).astype(np.int64))
    values = torch.from_numpy(sparse_mx.data)
    shape = torch.Size(sparse_mx.shape)
    return torch.sparse_coo_tensor(indices, values, shape, dtype=torch.float32)

def normalize_tensor(sp_adj_tensor,edges=None, sub_graph_nodes=None,sp_degree=None):
    edge_index = sp_adj_tensor.coalesce().indices()
    edge_weight = sp_adj_tensor.coalesce().values()
    shape = sp_adj_tensor.shape
    #num_nodes= sp_adj_tensor.size(0)

    row, col = edge_index
    if sp_degree is None:
        deg = torch.sparse.sum(sp_adj_tensor,1).to_dense().flatten()
    else:
        deg = sp_degree
        for i in range(len(edges)):
            idx = sub_graph_nodes[0,i]
            deg[idx] = deg[idx] + edges[i]
        last_deg = torch.sparse.sum(sp_adj_tensor[-1]).unsqueeze(0).data
        deg = torch.cat((deg,last_deg))
        
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0

    values = deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]
    nor_adj_tensor = torch.sparse_coo_tensor(edge_index, values, shape, dtype=torch.float32)
    del edge_index, edge_weight, values, deg_inv_sqrt
    return nor_adj_tensor

def add_edge_sparse_coo(sparse_adj, src_node, dst_node, weight=1.0):


    old_indices = sparse_adj.coalesce().indices()         
    old_values = sparse_adj.coalesce().values()            
    old_size = sparse_adj.coalesce().size()                # (n_nodes, n_nodes)
    
    new_edge_indices0 = torch.tensor([[src_node], [dst_node]], 
                                    device=sparse_adj.device)
    new_edge_indices1 = torch.tensor([[dst_node], [src_node]], 
                                    device=sparse_adj.device)
    new_edge_value = torch.tensor([weight], 
                                  dtype=old_values.dtype, 
                                  device=sparse_adj.device)
    
    new_indices = torch.cat([old_indices, new_edge_indices0, new_edge_indices1], dim=1)
    new_values = torch.cat([torch.ones_like(old_values, device=sparse_adj.device), new_edge_value, new_edge_value])
    
    new_sparse_adj = torch.sparse_coo_tensor(
        indices=new_indices,
        values=new_values,
        size=(old_size[0]+1, old_size[1]+1),
        device=sparse_adj.device
    ).coalesce()
    
    return new_sparse_adj

def add_self_loops_sparse_coo(sparse_adj, weight=1.0):

    old_adj = sparse_adj.coalesce()
    old_indices = old_adj.indices()          
    old_values = old_adj.values()            
    old_size = old_adj.size()                # (n_nodes, n_nodes)

    n_nodes = old_size[0]
    
    self_loop_indices = torch.arange(n_nodes, device=sparse_adj.device).unsqueeze(0)
    self_loop_indices = torch.cat([self_loop_indices, self_loop_indices], dim=0)  # 形状: [2, n_nodes]
    self_loop_values = torch.full((n_nodes,), 
                                 weight, 
                                 dtype=old_values.dtype, 
                                 device=sparse_adj.device)
    
    existing_self_loops = (old_indices[0] == old_indices[1])
    if existing_self_loops.any():
        nodes_with_self_loops = old_indices[0, existing_self_loops]

        all_nodes = torch.arange(n_nodes, device=sparse_adj.device)
        mask = torch.ones(n_nodes, dtype=torch.bool, device=sparse_adj.device)
        mask[nodes_with_self_loops] = False
        
        if mask.any():
            self_loop_indices = self_loop_indices[:, mask]
            self_loop_values = self_loop_values[mask]
        else:
            return sparse_adj
    
    if self_loop_indices.shape[1] > 0:  
        new_indices = torch.cat([old_indices, self_loop_indices], dim=1)
        new_values = torch.cat([old_values, self_loop_values])
    else:
        new_indices = old_indices
        new_values = old_values
    
    new_sparse_adj = torch.sparse_coo_tensor(
        indices=new_indices,
        values=new_values,
        size=old_size,
        device=sparse_adj.device
    )
    
    return new_sparse_adj

def largest_connected_components(adj, n_components=1):
    _, component_indices = connected_components(adj)
    component_sizes = np.bincount(component_indices)
    components_to_keep = np.argsort(component_sizes)[::-1][:n_components]  # reverse order to sort descending
    nodes_to_keep = [
        idx for (idx, component) in enumerate(component_indices) if component in components_to_keep

    ]
    print("Selecting {0} largest connected components".format(n_components))
    return nodes_to_keep

def save_largest_connected_graph(data, device):
    data.edge_index = to_undirected(data.edge_index)
    edge_index, _ = add_self_loops(data.edge_index, num_nodes=data.num_nodes)
    data.edge_index = edge_index
    adj = create_scipy_csr_from_edge_index(data.edge_index, (data.num_nodes, data.num_nodes))
    #lcc = largest_connected_components(adj)
    #adj = adj[lcc][:, lcc]
    #data.x = data.x[lcc]
    #data.y= data.y[lcc]
    #n = adj.shape[0]
    #data.num_nodes = n
    adj_tensor = sparse_mx_to_torch_sparse_coo_tensor(adj).to(device)
    #adj_tensor = normalize_tensor(adj_tensor)
    data.adj = adj_tensor
    data.nfeat = data.x.shape[-1]
    data.nclass = data.y.unique().shape[0]
    return data