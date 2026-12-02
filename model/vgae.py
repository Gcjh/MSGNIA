from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import negative_sampling


@dataclass(frozen=True)
class VGAELoss:
    total: Tensor
    feature: Tensor
    topology: Tensor
    kl: Tensor


class GraphVAE(nn.Module):
    """Two-layer graph encoder with feature and topology decoders (paper Eq. 4)."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, latent_dim: int = 32):
        super().__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.mu_head = nn.Linear(hidden_dim, latent_dim)
        self.logvar_head = nn.Linear(hidden_dim, latent_dim)
        self.feature_decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.Softplus(),
            nn.Linear(hidden_dim, input_dim),
        )
        # Compatibility for the old evaluation scripts; the Ver3 entrypoint uses
        # feature_decoder explicitly.
        self.decoder = self.feature_decoder
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.conv1.reset_parameters()
        self.conv2.reset_parameters()
        for module in self.feature_decoder:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        for head in (self.mu_head, self.logvar_head):
            nn.init.xavier_uniform_(head.weight)
            nn.init.zeros_(head.bias)

    def encode(self, x: Tensor, edge_index: Tensor) -> tuple[Tensor, Tensor]:
        h = F.relu(self.conv1(x, edge_index))
        h = F.relu(self.conv2(h, edge_index))
        return self.mu_head(h), self.logvar_head(h).clamp(-10.0, 10.0)

    @staticmethod
    def reparameterize(mu: Tensor, logvar: Tensor) -> Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    @staticmethod
    def topology_logits(z: Tensor, edge_index: Tensor) -> Tensor:
        src, dst = edge_index
        return (z[src] * z[dst]).sum(dim=-1)

    def decode_features(self, z: Tensor) -> Tensor:
        return self.feature_decoder(z)

    def forward(self, x: Tensor, edge_index: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        mu, logvar = self.encode(x, edge_index)
        z = self.reparameterize(mu, logvar) if self.training else mu
        return self.decode_features(z), z, mu, logvar

    def elbo_loss(
        self,
        x: Tensor,
        edge_index: Tensor,
        node_index: Tensor | None = None,
        kl_weight: float = 0.01,
        feature_weight: float = 1.0,
        topology_weight: float = 1.0,
    ) -> VGAELoss:
        x_hat, z, mu, logvar = self(x, edge_index)
        nodes = node_index if node_index is not None else torch.arange(x.size(0), device=x.device)
        feature = F.mse_loss(x_hat[nodes], x[nodes])

        pos = edge_index[:, edge_index[0] != edge_index[1]]
        neg = negative_sampling(
            pos,
            num_nodes=x.size(0),
            num_neg_samples=pos.size(1),
            method="sparse",
        )
        pos_loss = F.binary_cross_entropy_with_logits(
            self.topology_logits(z, pos), torch.ones(pos.size(1), device=x.device)
        )
        neg_loss = F.binary_cross_entropy_with_logits(
            self.topology_logits(z, neg), torch.zeros(neg.size(1), device=x.device)
        )
        topology = 0.5 * (pos_loss + neg_loss)
        kl = -0.5 * torch.mean(torch.sum(1 + logvar[nodes] - mu[nodes].square() - logvar[nodes].exp(), dim=1))
        total = feature_weight * feature + topology_weight * topology + kl_weight * kl
        return VGAELoss(total=total, feature=feature, topology=topology, kl=kl)
