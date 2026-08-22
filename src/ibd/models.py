import pandas as pd
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
from torch.nn import Sequential

# torch geometric imports
from torch_geometric.nn import VGAE, GAE, InnerProductDecoder, Sequential as PyGSequential
from torch_geometric.nn import GCNConv, GATConv
from torch_geometric.data import Data

from torch_geometric.nn.models.autoencoder import MAX_LOGSTD

from torch_geometric.utils import negative_sampling

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, roc_auc_score, average_precision_score

from typing import Optional

# internal imports
from ibd.config import set_seed, SEED

set_seed()

class AE(nn.Module):
    """
    Autoencoder (AE) model for dimensionality reduction and feature extraction."""
    def __init__(self, input_dim: int, hidden_dims: list, latent_dim: int, dropout_rate: float):
        super(AE, self).__init__()
        encoder_layers = []
        self.input_dim = input_dim
        for h_dim in hidden_dims:
            encoder_layers.append(nn.Linear(input_dim, h_dim))
            encoder_layers.append(nn.ReLU())
            encoder_layers.append(nn.Dropout(dropout_rate))
            input_dim = h_dim
        # final layer to latent space
        encoder_layers.append(nn.Linear(input_dim, latent_dim))
        # create encoder as a sequential model
        self.encoder = Sequential(*encoder_layers)

        decoder_layers = []
        for h_dim in reversed(hidden_dims):
            decoder_layers.append(nn.Linear(latent_dim, h_dim))
            decoder_layers.append(nn.ReLU())
            decoder_layers.append(nn.Dropout(dropout_rate))
            latent_dim = h_dim
        # final layer to reconstruct input
        decoder_layers.append(nn.Linear(latent_dim, self.input_dim))
        # create decoder as a sequential model
        self.decoder = Sequential(*decoder_layers)

    def forward(self, x):
        z = self.encode(x)
        x_reconstructed = self.decode(z)
        return x_reconstructed, z

    def encode(self, x):
        z = self.encoder(x)
        return z

    def decode(self, z):
        x_reconstructed = self.decoder(z)
        return x_reconstructed

    def loss(self, x, x_reconstructed):
        return F.mse_loss(x_reconstructed, x, reduction='mean')


class DAE(AE):
    """
    Denoising Autoencoder (DAE) model for dimensionality reduction and feature extraction.
    """
    def __init__(self, input_dim: int, hidden_dims: list, latent_dim: int, dropout_rate: float, noise_factor: float):
        super(DAE, self).__init__(input_dim, hidden_dims, latent_dim, dropout_rate)
        self.noise_factor = noise_factor

    # redefine forward method to add noise to input during training
    def forward(self, x, training=True):
        z = self.encode(x, training)
        x_reconstructed = self.decoder(z)
        return x_reconstructed, z

    def encode(self, x, training=True):
        if training:
            noise = torch.randn_like(x) * self.noise_factor
            xn = x + noise
        else:
            xn = x
        z = self.encoder(xn)
        return z

class VAE(nn.Module):
    """
    Variational Autoencoder (VAE) model
    """
    def __init__(self, input_dim: int, hidden_dims: list, latent_dim: int, dropout_rate: float):
        super(VAE, self).__init__()
        self.input_dim = input_dim
        encoder_layers = []
        for h_dim in hidden_dims:
            encoder_layers.append(nn.Linear(input_dim, h_dim))
            encoder_layers.append(nn.ReLU())
            encoder_layers.append(nn.Dropout(dropout_rate))
            input_dim = h_dim
        # final layer to latent space
        self.fc_mu = nn.Linear(input_dim, latent_dim)
        self.fc_logvar = nn.Linear(input_dim, latent_dim)

        # create encoder as a sequential model
        self.encoder = Sequential(*encoder_layers)

        decoder_layers = []
        for h_dim in reversed(hidden_dims):
            decoder_layers.append(nn.Linear(latent_dim, h_dim))
            decoder_layers.append(nn.ReLU())
            decoder_layers.append(nn.Dropout(dropout_rate))
            latent_dim = h_dim
        # final layer to reconstruct input
        decoder_layers.append(nn.Linear(latent_dim, self.input_dim))
        # create decoder as a sequential model
        self.decoder = Sequential(*decoder_layers)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_reconstructed = self.decode(z)
        return x_reconstructed, mu, logvar, z

    def encode(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def decode(self, z):
        x_reconstructed = self.decoder(z)
        return x_reconstructed

    def recon_loss(self, x, x_reconstructed):
        # mean over batch and feature dimensions
        return F.mse_loss(x_reconstructed, x, reduction='mean')

    def kl_loss(self, mu, logvar):
        # mean over batch and latent dimensions
        return -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

    def loss(self, x, x_reconstructed, mu, logvar):
        recon_loss = self.recon_loss(x, x_reconstructed)
        kl_loss = self.kl_loss(mu, logvar)
        return recon_loss + kl_loss, recon_loss, kl_loss

class BetaVAE(VAE):
    """
    Beta Variational Autoencoder (BetaVAE) model
    """
    def __init__(self, input_dim: int, hidden_dims: list, latent_dim: int, dropout_rate: float, beta: float = 1.0):
        super(BetaVAE, self).__init__(input_dim, hidden_dims, latent_dim, dropout_rate)

        self.beta = beta  # coefficent for KL divergence in the loss function
    def loss(self, x, x_reconstructed, mu, logvar):
        recon_loss = self.recon_loss(x, x_reconstructed)
        kl_loss = self.kl_loss(mu, logvar)
        return recon_loss + self.beta * kl_loss, recon_loss, kl_loss

def gaussian_kernel_mmd(x, y, sigma=1.0):
    """
    Square MMD between two sets of latent points using RBF kernel.
    """
    def rbf_kernel(a, b, sigma):
        dist = torch.cdist(a, b) ** 2
        return torch.exp(-dist / (2 * sigma ** 2))

    K_xx = rbf_kernel(x, x, sigma).mean()
    K_yy = rbf_kernel(y, y, sigma).mean()
    K_xy = rbf_kernel(x, y, sigma).mean()

    mmd = K_xx + K_yy - 2 * K_xy
    return mmd

class BatchVAE(BetaVAE):
    """
    Batch Variational Autoencoder (BatchVAE) model for batch effect correction.
    """
    def __init__(self, input_dim: int, hidden_dims: list, latent_dim: int,
                 n_batches: int,
                dropout_rate: float, beta: float = 1.0, mmd_weight: float = 1.0):
        super(BatchVAE, self).__init__(input_dim, hidden_dims, latent_dim, dropout_rate, beta)
        # Initialize the base VAE components
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.n_batches = n_batches

        enc_in = input_dim + n_batches  # input dimension for encoder includes batch info
        encoder_layers = []
        for h_dim in hidden_dims:
            encoder_layers.append(nn.Linear(enc_in, h_dim))
            encoder_layers.append(nn.ReLU())
            encoder_layers.append(nn.Dropout(dropout_rate))
            enc_in = h_dim
        # final layer to latent space
        self.fc_mu = nn.Linear(enc_in, latent_dim)
        self.fc_logvar = nn.Linear(enc_in, latent_dim)

        # create encoder as a sequential model
        self.encoder = Sequential(*encoder_layers)

        # decoder layers
        dec_in = latent_dim + n_batches  # input dimension for decoder includes batch info
        decoder_layers = []
        for h_dim in reversed(hidden_dims):
            decoder_layers.append(nn.Linear(dec_in, h_dim))
            decoder_layers.append(nn.ReLU())
            decoder_layers.append(nn.Dropout(dropout_rate))
            dec_in = h_dim
        # final layer to reconstruct input
        decoder_layers.append(nn.Linear(dec_in, self.input_dim))
        # create decoder as a sequential model
        self.decoder = Sequential(*decoder_layers)

        # Encoder sees batch one-hot encoded information + input data

        self.mmd_weight = mmd_weight  # weight for MMD loss in the total loss function

    def encode(self, x, batch_onehot):
        h = self.encoder(torch.cat([x, batch_onehot], dim=1))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def decode(self, z, batch_onehot):
        x_reconstructed = self.decoder(torch.cat([z, batch_onehot], dim=1))
        return x_reconstructed

    
    def forward(self, x, batch_onehot):
        mu, logvar = self.encode(x, batch_onehot)
        z = self.reparameterize(mu, logvar)
        x_reconstructed = self.decode(z, batch_onehot)
        return x_reconstructed, mu, logvar, z

    def loss(self, x, x_reconstructed, mu, logvar, batch_labels: np.ndarray):
        recon_loss = self.recon_loss(x, x_reconstructed)
        kl_loss = self.kl_loss(mu, logvar)

        # Compute MMD loss between latent representations of different batches
        mmd_loss = torch.tensor(0.0, device=x.device)
        if self.mmd_weight > 0:
            unique_batches = np.unique(batch_labels)
            if len(unique_batches) > 1:
                # mmd loss is computed between all pairs of batches
                pair_mmds = []
                for i in range(len(unique_batches)):
                    for j in range(i + 1, len(unique_batches)):
                        batch_i = unique_batches[i]
                        batch_j = unique_batches[j]
                        z_i = mu[batch_labels == batch_i]
                        z_j = mu[batch_labels == batch_j]
                        if len(z_i) > 0 and len(z_j) > 0:  # Ensure there are samples in both batches
                            pair_mmds.append(gaussian_kernel_mmd(z_i, z_j))

                if pair_mmds:
                    mmd_loss = torch.mean(torch.stack(pair_mmds))

        total_loss = recon_loss + self.beta * kl_loss + self.mmd_weight * mmd_loss
        
        return total_loss, recon_loss, kl_loss, mmd_loss

# VGAE using GCNConv layers like original VGAE paper
# https://github.com/tkipf/gae (TF implementation) 
# https://github.com/DaehanKim/vgae_pytorch/blob/master (Pytorch implementation)

# GCNEncoder for GAE/VGAE
class GCNEncoder(nn.Module):
    """
    Two-layer GCN encoder for GAE/VGAE

    Note: No need to normalize adjacency matrix as GCNConv in PyG does it internally
    """

    def __init__(self, in_dim: int, hidden_dims: list, latent_dim: int, dropout: float = 0.0, variational: bool = True):
        super(GCNEncoder, self).__init__()

        self.in_dim = in_dim
        self.variational = variational

        modules = []
        prev_dim = in_dim

        for i, h_dim in enumerate(hidden_dims):
            x_in = 'x' if i == 0 else f'x{i}'
            x_out = f'x{i+1}'

            modules.append((GCNConv(prev_dim, h_dim), f'{x_in}, edge_index -> {x_out}'))
            modules.append((nn.ReLU(), f'{x_out} -> {x_out}'))
            modules.append((nn.Dropout(p=dropout), f'{x_out} -> {x_out}'))
            prev_dim = h_dim

        self.encoder = PyGSequential('x, edge_index', modules)

        # final layer to latent space
        if self.variational:
            self.mu_layer = GCNConv(prev_dim, latent_dim)
            self.logstd_layer = GCNConv(prev_dim, latent_dim)
        else:
            self.z_layer = GCNConv(prev_dim, latent_dim)


    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        # for GAE, return z directly; for VGAE, return mu and logvar for reparameterization and sampling in VGAE
        h = self.encoder(x, edge_index)

        if self.variational:
            mu = self.mu_layer(h, edge_index)
            logstd = self.logstd_layer(h, edge_index)
            return mu, logstd
        else:
            z = self.z_layer(h, edge_index)
            return z
    
# GATEncoder for GAE/VGAE
class GATEncoder(nn.Module):
    """
    Two-layer GAT encoder
    """

    def __init__(self, in_dim: int, hidden_dims: list, latent_dim: int, dropout: float = 0.0, variational: bool = True, heads: int = 1):
        super(GATEncoder, self).__init__()

        self.in_dim = in_dim
        self.variational = variational

        modules = []
        prev_dim = in_dim

        for i, h_dim in enumerate(hidden_dims):
            x_in = 'x' if i == 0 else f'x{i}'
            x_out = f'x{i+1}'
            modules.append((GATConv(prev_dim, h_dim, heads=heads, dropout=dropout, concat=True), 
                            f'{x_in}, edge_index -> {x_out}'))
            modules.append((nn.ReLU(), f'{x_out} -> {x_out}'))
            modules.append((nn.Dropout(p=dropout), f'{x_out} -> {x_out}'))
            prev_dim = h_dim * heads  # output dimension is hidden_dim * heads if concat=True

        self.encoder = PyGSequential('x, edge_index', modules)

        # final layer to latent space
        if self.variational:
            self.mu_layer = GATConv(prev_dim, latent_dim, heads=1, dropout=dropout, concat=False)
            self.logstd_layer = GATConv(prev_dim, latent_dim, heads=1, dropout=dropout, concat=False)
        else:
            self.z_layer = GATConv(prev_dim, latent_dim, heads=1, dropout=dropout, concat=False)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x, edge_index)

        if self.variational:
            mu = self.mu_layer(h, edge_index)
            logstd = self.logstd_layer(h, edge_index)
            return mu, logstd
        else:
            z = self.z_layer(h, edge_index)
            return z

# Similar to CellVGAE implementation
# Implement VGAE version of using GAT encoder where attention weights are returned for interpretability 
# see cellVGAE - must define own function for VGAE since PyG's VGAE does not support returning attention weights from the encoder
class ProtVGAE(VGAE):
    """
    VGAE model with GAT encoder that returns attention weights for interpretability.

    Inherits reparameterize, recon_loss, and kl_loss from VGAE class in PyG.
    """
    def __init__(self, encoder: nn.Module, decoder: nn.Module, variational: bool):
        super().__init__(encoder, decoder=decoder) # PYG's VGAE class handles encoder and decoder

        self.variational = variational

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> tuple:
        """
        attn_weights is a tuple of (hidden_attn_weight, mu_attn_weight, logstd_attn_weight) if variational=True
        or (hidden_attn_weight, z_attn_weight) if variational=False
        """

        if self.variational:
            self.__mu__, self.__logstd__, attn_weights = self.encoder(x, edge_index)
            self.__logstd__ = torch.clamp(self.__logstd__, max=MAX_LOGSTD)  # clamp logstd to avoid numerical instability
            return self.__mu__, self.__logstd__, attn_weights
        else:
            z, attn_weights = self.encoder(x, edge_index)
        return z, attn_weights

    def decode(self, z: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Decode latent representation into reconstructed adjacency matrix
        """
        return self.decoder(z, edge_index) # return reconstructed adjacency matrix

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> tuple:
        """
        Forward pass through the VGAE model.

        Returns:
            - If variational=True: (reconstructed adjacency matrix, mu, logstd, attention weights)
            - If variational=False: (reconstructed adjacency matrix, z, attention weights)
        """
        if self.variational:
            mu, logstd, attn_weights = self.encode(x, edge_index)
            z = self.reparametrize(mu, logstd)
            return z, mu, logstd, attn_weights
        else:
            z, attn_weights = self.encode(x, edge_index)

            return z, attn_weights



# encoder returning attention weights for interpretability 
class AttEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dims, latent_dim, heads, dropout, variational=True):
        super(AttEncoder, self).__init__()

        self.in_dim = in_dim
        self.num_hidden_layers = len(hidden_dims)
        self.heads = heads
        self.dropout = dropout
        self.variational = variational

        self.hidden_layers = nn.ModuleList()

        prev_dim = in_dim
        for i, h_dim in enumerate(hidden_dims):
            x_in = 'x' if i == 0 else f'x{i}'
            x_out = f'x{i+1}'
            self.hidden_layers.append(GATConv(prev_dim, h_dim, heads=heads, dropout=dropout, concat=True))
            prev_dim = h_dim * heads # output dimension is hidden_dim * heads since concat=True

        if self.variational:
            self.mu_layer = GATConv(prev_dim, latent_dim, heads=1, dropout=dropout, concat=False)
            self.logstd_layer = GATConv(prev_dim, latent_dim, heads=1, dropout=dropout, concat=False)
        else: 
            self.z_layer = GATConv(prev_dim, latent_dim, heads=1, dropout=dropout, concat=False)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> tuple:
        hidden_attention_weights = []

        h = x
        for layer in self.hidden_layers:
            h, attn_weights = layer(h, edge_index, return_attention_weights=True)
            hidden_attention_weights.append(attn_weights)

            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)

        if self.variational:
            mu, mu_attn_weights = self.mu_layer(h, edge_index, return_attention_weights=True)
            logstd, logstd_attn_weights = self.logstd_layer(h, edge_index, return_attention_weights=True)

            return mu, logstd, (hidden_attention_weights, mu_attn_weights, logstd_attn_weights)
        else:
            z, z_attn_weights = self.z_layer(h, edge_index, return_attention_weights=True)
            return z, (hidden_attention_weights, z_attn_weights)

"""
Adversarially Regularized Variational Graph Autoencoder (ARVGA) model 
with GAT encoder and discriminator for adversarial regularization.
"""


class Discriminator(nn.Module):
    """
    MLP discriminator distingshing real prior samples N(0, 1)
    from latent vector generated by the encoder.

    Standard architecture: fully connected layer with decreasing width, 
    ending in a single logit
    """

    def __init__(self, latent_dim: int, hidden_dim: int):
        super().__init__()
        # can modify architecture here since latent_dim is usually small (2, 4, 8, 16)

        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            # nn.Linear(hidden_dim, hidden_dim // 2),
            # nn.ReLU(),
            nn.Linear(hidden_dim, 1) # logit - real (prior) or fake (encoder)
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.mlp(z)
    
class ARGA(nn.Module):
    """
    Adversarially Regularized (Variational) Graph Autoencoder 

    Set variational=False for ARGA, variational=True for ARVGA (probabilistic encoder)
    
    3 main components:
    1. Encoder: GCN encoder to learn latent representation of nodes
    2. Decoder: inner product decoder to reconstruct adjacency matrix from latent representation
    3. Discriminator: MLP discriminator to distinguish between latent representation and samples from prior distribution (N(0, 1))
 
    Training has 3 losses:
    1. Reconstruction loss -> updates encoder and decoder
    2. Discriminator loss -> updates discriminator only
    3. Adversarial loss -> updates encoder only (encoder tries to fool discriminator)
   """

    def __init__(self, in_dim: int, hidden_dims: list, latent_dim: int, 
                 variational: bool, 
                 heads: int,
                 discriminator_hidden_dim: int,
                 dropout: float = 0.0):
        super().__init__()

        self.variational = variational
        self.encoder = GATEncoder(in_dim=in_dim, 
                                  hidden_dims=hidden_dims,
                                  latent_dim=latent_dim,
                                  variational=variational,
                                  heads=heads,
                                  dropout=dropout)
        
        self.decoder = InnerProductDecoder() # reconstruct features

        self.discriminator = Discriminator(latent_dim=latent_dim, 
                                           hidden_dim=discriminator_hidden_dim)

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Encode input features into latent representation
        """
        # if variational, encoder returns mu, logvar; else returns z
        z = self.encoder(x, edge_index)

        return z

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> tuple:
        return self.encode(x, edge_index)
    
    def decode(self, z: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Decode latent representation into reconstructed adjacency matrix
        """

        return self.decoder(z, edge_index) # return reconstructed adjacency matrix
    
    def recon_loss(self, z: torch.Tensor, edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
        """
        Compute reconstruction loss between original adjacency matrix and reconstructed adjacency matrix
        """
       
       # postive edge logits
        pos_edge_logits = self.decoder(z, edge_index, sigmoid=False)
        pos_edge_labels = torch.ones(pos_edge_logits.size(0), device=z.device)

        # negative edge logits
        neg_edge_index = negative_sampling(edge_index=edge_index, 
                                           num_nodes=num_nodes, 
                                           num_neg_samples=edge_index.size(1))
        
        neg_logits = self.decoder(z, neg_edge_index, sigmoid=False)
        neg_labels = torch.zeros(neg_logits.size(0), device=z.device)

        # bce
        logits = torch.cat([pos_edge_logits, neg_logits], dim=0)
        labels = torch.cat([pos_edge_labels, neg_labels], dim=0)

        return F.binary_cross_entropy_with_logits(logits, labels)

    def discriminator_loss(self, z: torch.Tensor) -> torch.Tensor:
        """
        Compute discriminator loss between:
            - latent representation,
            - and samples from prior distribution

        Discriminator tries to distinguish between real samples from prior distribution and fake samples from encoder

        Discriminator should not backpropgate into encoder
        """
        real_z = torch.randn_like(z) # sample from prior distribution N(0, 1)

        real_logits = self.discriminator(real_z)
        fake_logits = self.discriminator(z.detach()) # detach so that gradients do not flow into encoder

        real_labels = torch.ones(real_logits.size(0), device=z.device)
        fake_labels = torch.zeros(fake_logits.size(0), device=z.device)

        real_loss = F.binary_cross_entropy_with_logits(real_logits.squeeze(), real_labels)
        fake_loss = F.binary_cross_entropy_with_logits(fake_logits.squeeze(), fake_labels)

        return real_loss + fake_loss

    def generator_loss(self, z: torch.Tensor) -> torch.Tensor:
        """
        Encoder adversarial loss:
            encoder tries to fool discriminator into thinking that latent representation
            is from prior distribution
        
        Unlike in discriminator loss, do not detach z here, 
        so that gradients flow into encoder

        Discriminator weights are frozen:
            - handled in training loop by not calling optimizer.step() for discriminator when computing generator loss
        """

        fake_logits = self.discriminator(z)
        real_labels = torch.ones(fake_logits.size(0), device=z.device)

        return F.binary_cross_entropy_with_logits(fake_logits.squeeze(), real_labels)
    
    def test(self, z: torch.Tensor, pos_edge_index: torch.Tensor, neg_edge_index: Optional[torch.Tensor] = None) -> tuple:
        """
        Test model on test set
        """
        pos_logits = self.decoder(z, pos_edge_index)
        pos_labels = torch.ones(pos_logits.size(0), device=z.device)

        if neg_edge_index is not None:
            neg_logits = self.decoder(z, neg_edge_index)
            neg_labels = torch.zeros(neg_logits.size(0), device=z.device)

            logits = torch.cat([pos_logits, neg_logits], dim=0).cpu().numpy()
            labels = torch.cat([pos_labels, neg_labels], dim=0).cpu().numpy()
        else:
            logits = pos_logits.sigmoid().cpu().numpy()
            labels = pos_labels.cpu().numpy()

        auc = roc_auc_score(labels, logits)
        ap = average_precision_score(labels, logits)

        return auc, ap
    
class ARVGA(ARGA):
    """
    Adversarially Regularized Variational Graph Autoencoder

    Inherits from ARGA, but overrides encode() to return mu, logstd instead of z
    """
    def reparameterize(self, mu: torch.Tensor, logstd: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick to sample from N(mu, sigma^2) from N(0, 1)
        """
        if self.training:
            return mu + torch.randn_like(logstd) * torch.exp(logstd)
        else:
            return mu

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> tuple:
        """
        Encode input features into latent representation
        """
        self.__mu__, self.__logstd__ = self.encoder(x, edge_index)
        self.__logstd__ = torch.clamp(self.__logstd__, max=MAX_LOGSTD)  # clamp logstd to avoid numerical instability
        return self.__mu__, self.__logstd__

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> tuple:
        """
        Forward pass through the ARVGA model.

        Returns:
            - (z, mu, logstd)
        """
        mu, logstd = self.encode(x, edge_index)
        z = self.reparameterize(mu, logstd)
        return z, mu, logstd

    def kl_loss(self, mu=None, logstd=None) -> torch.Tensor:
        """
        Compute KL divergence loss between latent representation and prior distribution N(0, 1)
        """
        mu = self.__mu__ if mu is None else mu
        logstd = self.__logstd__ if logstd is None else logstd
        return -0.5 * torch.mean(1 + 2 * logstd - mu.pow(2) - (2 * logstd).exp())

"""
Unused Deep Embedded Clustering (DEC)
"""
class DEC(nn.Module):
    """
    Deep Embedded Clustering (DEC) model for clustering in latent space.
    """
    def __init__(self, input_dim: int, hidden_dims: list, latent_dim: int, dropout_rate: float):
        super(DEC, self).__init__()
        encoder_layers = []
        self.input_dim = input_dim
        for h_dim in hidden_dims:
            encoder_layers.append(nn.Linear(input_dim, h_dim))
            encoder_layers.append(nn.BatchNorm1d(h_dim))
            encoder_layers.append(nn.ReLU())
            encoder_layers.append(nn.Dropout(dropout_rate))
            input_dim = h_dim
        # final layer to latent space
        encoder_layers.append(nn.Linear(input_dim, latent_dim))
        # create encoder as a sequential model
        self.encoder = nn.Sequential(*encoder_layers)

        decoder_layers = []
        for h_dim in reversed(hidden_dims):
            decoder_layers.append(nn.Linear(latent_dim, h_dim))
            decoder_layers.append(nn.BatchNorm1d(h_dim))
            decoder_layers.append(nn.ReLU())
            decoder_layers.append(nn.Dropout(dropout_rate))
            latent_dim = h_dim
        # final layer to reconstruct input
        decoder_layers.append(nn.Linear(latent_dim, self.input_dim))
        # create decoder as a sequential model
        self.decoder = nn.Sequential(*decoder_layers)


    def forward(self, x):
        z = self.encoder(x)
        x_reconstructed = self.decoder(z)
        return x_reconstructed, z

    def soft_assign(self, z, centroids, alpha=1.0):
        """
        Compute soft assignments of data points to cluster centroids using Student's t-distribution.
        """
        # Compute squared Euclidean distance between z and centroids
        dist = torch.sum((z.unsqueeze(1) - centroids.unsqueeze(0)) ** 2, dim=2)
        # Compute soft assignments
        q = (1.0 + dist / alpha) 
        q = q ** ((alpha + 1.0) / -2.0)
        q = q / torch.sum(q, dim=1, keepdim=True)
        return q

    def target_distribution(self, q):
        """
        Compute target distribution for clustering.
        """
        p = q ** 2 / torch.sum(q, dim=0)
        return (p.t() / torch.sum(p, dim=1)).t()

"""
DAEGC - unified clustering framework for graph data with GAT encoder and Student's t-distribution based clustering layer
"""
class GAT(nn.Module):
    """
    Two-layer GAT encoder 

    Layer 1: Uses M (2-hop adjacency) for attention 

    Layer 2: Uses A (original adjacency) for final embedding
    """

    def __init__(self, in_dim: int, hidden_dim: int, latent_dim: int, heads: int = 1, dropout: float = 0.0):
        super().__init__()
        
        # Layer 1
        self.gat1 = GATConv(in_dim, hidden_dim, heads=heads, dropout=dropout, concat=True)


        # Layer 2 - concat is True from the first layer, so input dimension is hidden_dim * heads
        self.gat2 = GATConv(hidden_dim * heads, latent_dim, heads=1, concat=False, dropout=dropout)

        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_index_M: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : torch.Tensor
            Input node features of shape (num_nodes, in_dim).
        edge_index : torch.Tensor
            Edge indices of the original graph of shape (2, |E|).
        edge_index_M : torch.Tensor
            Edge indices of the 2-hop adjacency graph of shape (2, |E_M|).

        Returns
        -------
        z : torch.Tensor
            Output node embeddings of shape (num_nodes, latent_dim).
        """

        # Layer 1: attention over M
        x = self.gat1(x, edge_index_M)
        x = F.elu(x)

        # Layer 2
        z = self.gat2(x, edge_index)

        return z
    
class ClusterLayer(nn.Module):
    """
    Cluster layer for Deep Embedded Clustering (DEC).
    This layer computes soft assignments of the input features to cluster centers.

    Use the Student's t-distribution to compute the soft assignments.

    Centroids are initailised with Xavier uniform and then overwriten with Kmeans centres
    before fine-tuning.
    """

    def __init__(self, n_clusters: int, latent_dim: int, v: int = 1):
        super().__init__()
        self.v = v
        self.n_clusters = n_clusters
        self.latent_dim = latent_dim\
        
        self.centroids = Parameter(torch.Tensor(n_clusters, latent_dim))
        nn.init.xavier_uniform_(self.centroids.data)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Compute soft cluster assignment Q via Student's t-distribution.

        q_ij = (1 + ||z_i - u_j||^2 / v)^(-(v+1)/2) / sum_j' (1 + ||z_i - u_j'||^2 / v)^(-(v+1)/2)

        where:
        - z_i is the embedding of node i
        - u_j is the cluster center of cluster j
        - v is the degrees of freedom parameter
        - sum_j' is the sum over all clusters

        Parameters
        ----------
        z : torch.Tensor
            Input node embeddings of shape (num_nodes, latent_dim).

        Returns
        -------
        q : torch.Tensor
            Soft assignments of shape (num_nodes, n_clusters).
        """
        # Compute the squared Euclidean distance between each embedding and each cluster center
        # z: (num_nodes, latent_dim)
        # centroids: (n_clusters, latent_dim)
        # We want to compute ||z_i - u_j||^2 for all i, j
        # which can be done efficiently using broadcasting.
        # Expand z to (num_nodes, 1, latent_dim)
        z_expanded = z.unsqueeze(1) # (num_nodes, 1, latent_dim)

        distances = torch.sum(
            (z_expanded - self.centroids) ** 2, dim=2) # (num_nodes, n_clusters)
        
        # Student -t kernel
        q = (1.0 + distances / self.v) ** (-(self.v + 1) / 2)

        # Normalise rows to sum to 1
        q = q / torch.sum(q, dim=1, keepdim=True)

        return q # (num_nodes, n_clusters)
    
    def initialise_from_kmeans(self, centroids: np.ndarray):
        """
        Set centroid parameters from Kmeans cluster centres.
        Called after pretraining before fine-tuning begins.
        """

        self.centroids.data = torch.tensor(centroids, dtype=torch.float)


class DAEGC(nn.Module):
    """
    Deep Attentional Embedded Graph Clustering (DAEGC) model.

    Encoder: GAT with two layers
    Decoder: Inner product decoder for link prediction (reconstruction)
    Cluster: Student's t-distribution based soft assignment layer

    v = degrees of freedom parameter for Student's t-distribution, default 1
    """
    def __init__(self, in_dim: int, hidden_dim: int, latent_dim: int, n_clusters: int, heads: int = 1, dropout: float = 0.0, v: int = 1):
        super().__init__()
        self.encoder = GAT(in_dim, 
                           hidden_dim, 
                           latent_dim, 
                           heads=heads, 
                           dropout=dropout)
        
        self.decoder = InnerProductDecoder()

        self.cluster_layer = ClusterLayer(n_clusters, latent_dim, v=v)

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor, edge_index_M: torch.Tensor) -> torch.Tensor:
        """
        Encode the input features into latent embeddings.
        """
        z = self.encoder(x, edge_index, edge_index_M)
        return z

    def decode(self, z: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Decode the latent embeddings to reconstruct the adjacency matrix.
        """
        return self.decoder(z, edge_index)
    
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_index_M: torch.Tensor) -> tuple:
        """
        Full forward pass through the model.

        Parameters
        ----------
        x : torch.Tensor
            Input node features of shape (num_nodes, in_dim).
        edge_index : torch.Tensor
            Edge indices of the original graph of shape (2, |E|).
        edge_index_M : torch.Tensor
            Edge indices of the 2-hop adjacency graph of shape (2, |E_M|).

        Returns
        -------
        z : torch.Tensor
            Latent embeddings of shape (num_nodes, latent_dim).
        q : torch.Tensor
            Soft cluster assignments of shape (num_nodes, n_clusters).
        adj_reconstructed : torch.Tensor
            Reconstructed adjacency matrix of shape (num_nodes, num_nodes).
        """
        z = self.encode(x, edge_index, edge_index_M)
        q = self.cluster_layer(z)
        adj_reconstructed = self.decoder(z, edge_index)

        return z, q, adj_reconstructed
    
    def recon_loss(self, z: torch.Tensor, edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
        """
        Compute the reconstruction loss using binary cross-entropy.


        Parameters
        ----------
        z : torch.Tensor
            Latent embeddings of shape (num_nodes, latent_dim).
        edge_index : torch.Tensor
            Edge indices of the original graph of shape (2, |E|).
        num_nodes : int
            Number of nodes in the graph for negative sampling.
        """

        # Positive edge logits
        pos_logits = self.decode(z, edge_index)
        pos_labels = torch.ones(pos_logits.size(0), device=z.device)

        # Sample negative edges (non-existing edges)
        neg_edge_index = negative_sampling(edge_index, 
                                           num_nodes=num_nodes, 
                                           num_neg_samples=edge_index.size(1) # match the number of positive edges
                                           ) 

        neg_logits = self.decode(z, neg_edge_index)
        neg_labels = torch.zeros(neg_logits.size(0), device=z.device)

        # BCE with logits over pos + neg edges
        logits = torch.cat([pos_logits, neg_logits], dim=0)
        labels = torch.cat([pos_labels, neg_labels], dim=0)

        return F.binary_cross_entropy_with_logits(logits, labels)
    
    def clustering_loss(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """
        Compute the clustering loss using KL divergence between soft assignments q and target distribution p.

        KL (P || Q) = sum_i sum_j p_ij * log(p_ij / q_ij)
        
        Parameters
        ----------
        q : torch.Tensor
            Soft cluster assignments of shape (num_nodes, n_clusters).
        p : torch.Tensor
            Target distribution of shape (num_nodes, n_clusters).
        """
        return F.kl_div(q.log(), p, reduction='batchmean')
    
    def initialise_centroids(self,
                             x: torch.Tensor,
                             edge_index: torch.Tensor,
                             edge_index_M: torch.Tensor,
                             n_clusters: int,
                             random_state: int = SEED) -> np.ndarray:
        """
        Kmeans on pretrained Z to initialise cluster centres for DEC.
        Called after pretraining before fine-tuning begins.
        """

        self.eval()
        with torch.no_grad():
            z_np = self.encode(x, edge_index, edge_index_M).cpu().numpy()

        kmeans = KMeans(n_clusters=n_clusters,
                        init='k-means++',
                        n_init=20, 
                        random_state=random_state)
        
        labels = kmeans.fit_predict(z_np)

        self.cluster_layer.initialise_from_kmeans(kmeans.cluster_centers_)

        sc = silhouette_score(z_np, labels)
        print(f"Centrooids initialised from Kmeans. Silhouette score: {sc:.4f}")

        return labels