# coding: utf-8
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
import numpy as np

class GraphVAE(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim):
        super(GraphVAE, self).__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)

        #self.conv1 = nn.Linear(input_dim, hidden_dim)
        #self.conv2 = nn.Linear(hidden_dim, hidden_dim)

        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)

        #self.mlp = nn.Linear(input_dim, hidden_dim)
        self.conv_mu = nn.Linear(hidden_dim, latent_dim)
        self.conv_logvar = nn.Linear(hidden_dim, latent_dim)
        
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.ReLU()
        )

        self.reset_parameters()

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def encode(self, x, adj):
        x1 = F.relu(self.conv1(x, adj))
        x1 = self.ln1(x1)
        x2 = F.relu(self.conv2(x1, adj))
        x2 = self.ln2(x2)
        mu = self.conv_mu(x2)
        logvar = self.conv_logvar(x2)
        logvar = torch.clamp(logvar, min=-10, max=10)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        else:
            return mu

    def forward(self, x, adj):
        mu, logvar = self.encode(x, adj)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decoder(z)
        return x_hat, z, mu, logvar

    def loss_function(self, x, x_hat, mu, logvar, kl_weight=1.0):

        recons_loss = F.mse_loss(x_hat, x, reduction='mean')
        

        kl_loss = -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))
        
        total_loss = recons_loss + kl_weight * kl_loss
        return total_loss, recons_loss, kl_loss

