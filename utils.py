import gc
import os
import random
import numpy as np
import scipy.sparse as sp
import torch
from torch_geometric.utils import add_self_loops


def seed_setup(s):
    ### s == seed
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.manual_seed(s)
        torch.cuda.manual_seed(s)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        torch.use_deterministic_algorithms(True, warn_only=True)


def global_split(data, device, train_ratio, val_ratio, test_ratio, seed=42):
    """全局数据分割（非节点分割）"""
    torch.manual_seed(seed)
    np.random.seed(seed)

    num_nodes = data.num_nodes
    indices = torch.randperm(num_nodes)

    train_end = int(train_ratio * num_nodes)
    val_end = int((train_ratio + val_ratio) * num_nodes)

    idx_train = indices[:train_end]
    idx_val = indices[train_end:val_end]
    idx_test = indices[val_end:]

    # 移动到设备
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

    #划分邻接矩阵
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


def create_scipy_csr_from_edge_index(edge_index, shape=(3327, 3327), dtype=np.float32):
    """
    从PyTorch边索引创建SciPy CSR稀疏矩阵
    """
    # 转换为numpy数组
    edge_index_np = edge_index.cpu().numpy()
    # 提取行索引和列索引
    rows = edge_index_np[0]
    cols = edge_index_np[1]

    # 创建COO矩阵，然后转换为CSR
    coo_matrix = sp.coo_matrix(
        (np.ones(len(rows), dtype=dtype), (rows, cols)),
        shape=shape,
        dtype=dtype
    )
    # 转换为CSR格式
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


def save_largest_connected_graph(data, device):
    #data.edge_index = to_undirected(data.edge_index)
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
    del edge_index, adj, adj_tensor
    gc.collect()
    return data
