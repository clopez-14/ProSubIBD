from ibd.config import SEED, set_seed

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F


set_seed()

"""
Variations of Autoencoders (AE) for dimensionality reduction and feature extraction
1. Autoencoder (AE)
2. Denoising Autoencoder (DAE)
3. Variational Autoencoder (VAE)
4. Beta Variational Autoencoder (BetaVAE)
5. Batch Variational Autoencoder (BatchVAE)

Deep Embedded Clustering (DEC):
"""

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
        self.encoder = nn.Sequential(*encoder_layers)

        decoder_layers = []
        for h_dim in reversed(hidden_dims):
            decoder_layers.append(nn.Linear(latent_dim, h_dim))
            decoder_layers.append(nn.ReLU())
            decoder_layers.append(nn.Dropout(dropout_rate))
            latent_dim = h_dim
        # final layer to reconstruct input
        decoder_layers.append(nn.Linear(latent_dim, self.input_dim))
        # create decoder as a sequential model
        self.decoder = nn.Sequential(*decoder_layers)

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
        self.encoder = nn.Sequential(*encoder_layers)

        decoder_layers = []
        for h_dim in reversed(hidden_dims):
            decoder_layers.append(nn.Linear(latent_dim, h_dim))
            decoder_layers.append(nn.ReLU())
            decoder_layers.append(nn.Dropout(dropout_rate))
            latent_dim = h_dim
        # final layer to reconstruct input
        decoder_layers.append(nn.Linear(latent_dim, self.input_dim))
        # create decoder as a sequential model
        self.decoder = nn.Sequential(*decoder_layers)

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
        self.encoder = nn.Sequential(*encoder_layers)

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
        self.decoder = nn.Sequential(*decoder_layers)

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