"""Victim backbones for the fixed multi-dataset, multi-architecture protocol."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, SAGEConv
from torch_sparse import SparseTensor

from model.gcn import GCN


class GAT(nn.Module):
    """Two-layer GAT with the same 128-D hidden width as the formal GCN."""

    def __init__(self, nfeat: int, nhid: int, nclass: int, dropout: float = 0.5):
        super().__init__()
        if nhid % 8:
            raise ValueError("GAT hidden width must be divisible by eight heads")
        self.input_norm = nn.LayerNorm(nfeat)
        self.hidden = GATConv(nfeat, nhid // 8, heads=8, concat=True, dropout=0.0)
        self.hidden_norm = nn.LayerNorm(nhid)
        self.classifier = GATConv(nhid, nclass, heads=1, concat=False, dropout=0.0)
        self.dropout = float(dropout)

    def forward(self, x, edge_index, train_flag: bool = True):
        x = self.input_norm(x)
        x = self.hidden(x, edge_index)
        x = self.hidden_norm(F.elu(x))
        if train_flag:
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.classifier(x, edge_index)


class GraphSAGE(nn.Module):
    """Two-layer mean-aggregation GraphSAGE matched to the formal hidden width."""

    def __init__(self, nfeat: int, nhid: int, nclass: int, dropout: float = 0.5):
        super().__init__()
        self.input_norm = nn.LayerNorm(nfeat)
        self.hidden = SAGEConv(nfeat, nhid, aggr="mean")
        self.hidden_norm = nn.LayerNorm(nhid)
        self.classifier = SAGEConv(nhid, nclass, aggr="mean")
        self.dropout = float(dropout)

    @staticmethod
    def _sparse_mean_layer(layer, x, edge_index):
        # Algebraically identical to SAGEConv(mean), but sparse matrix
        # multiplication avoids materializing E x F messages on Flickr.
        if isinstance(edge_index, SparseTensor):
            adjacency = edge_index
            rowptr, _, _ = adjacency.csr()
            degree = (rowptr[1:] - rowptr[:-1]).to(x.dtype).clamp_min(1).unsqueeze(1)
            aggregated = adjacency.matmul(x) / degree
            output = layer.lin_l(aggregated)
            if layer.root_weight:
                output = output + layer.lin_r(x)
            return output
        source, destination = edge_index
        adjacency = torch.sparse_coo_tensor(
            torch.stack((destination, source)),
            torch.ones(source.numel(), device=x.device, dtype=x.dtype),
            (x.size(0), x.size(0)),
        ).coalesce()
        degree = torch.sparse.sum(adjacency, dim=1).to_dense().clamp_min(1).unsqueeze(1)
        aggregated = torch.sparse.mm(adjacency, x) / degree
        output = layer.lin_l(aggregated)
        if layer.root_weight:
            output = output + layer.lin_r(x)
        return output

    def forward(self, x, edge_index, train_flag: bool = True):
        x = self.input_norm(x)
        x = self._sparse_mean_layer(self.hidden, x, edge_index)
        x = self.hidden_norm(F.relu(x))
        if train_flag:
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self._sparse_mean_layer(self.classifier, x, edge_index)


def build_victim(name: str, nfeat: int, nhid: int, nclass: int):
    normalized = name.lower().replace("-", "")
    if normalized == "gcn":
        return GCN(nfeat=nfeat, nhid=nhid, nclass=nclass)
    if normalized == "gat":
        return GAT(nfeat, nhid, nclass)
    if normalized in {"graphsage", "sage"}:
        return GraphSAGE(nfeat, nhid, nclass)
    raise ValueError(f"unknown victim architecture: {name}")
