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
4. Deep Embedded Clustering (DEC)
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
        z = self.encoder(x)
        x_reconstructed = self.decoder(z)
        return x_reconstructed, z

    def loss(self, x, x_reconstructed):
        return F.mse_loss(x_reconstructed, x, reduction='mean')


class DAE (nn.Module):
    """
    Denoising Autoencoder (DAE) model for dimensionality reduction and feature extraction.
    """
    def __init__(self, input_dim: int, hidden_dims: list, latent_dim: int, dropout_rate: float, noise_factor: float):
        super(DAE, self).__init__()
        self.noise_factor = noise_factor
        self.input_dim = input_dim
        encoder_layers = []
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

    def forward(self, x, training=True):
        if training:
            noise = torch.randn_like(x) * self.noise_factor
            xn = x + noise
            xn = torch.clamp(xn, 0., 1.)  # ensure values are in [0, 1]
        else:
            xn = x
        z = self.encoder(xn)
        x_reconstructed = self.decoder(z)
        return x_reconstructed, z

    def loss(self, x, x_reconstructed):
        return F.mse_loss(x_reconstructed, x, reduction='mean')

class VAE(nn.Module):
    """
    Variational Autoencoder (VAE) model
    """
    def __init__(self, input_dim: int, hidden_dims: list, latent_dim: int, dropout_rate: float, beta: float = 1.0):
        super(VAE, self).__init__()
        self.beta = beta  # beta value for VAE loss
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
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        z = self.reparameterize(mu, logvar)
        x_reconstructed = self.decoder(z)
        return x_reconstructed, mu, logvar, z

    def recon_loss(self, x, x_reconstructed):
        return F.mse_loss(x_reconstructed, x, reduction='sum')

    def kl_loss(self, mu, logvar):
        return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

    def loss(self, x, x_reconstructed, mu, logvar):

        recon_loss = self.recon_loss(x, x_reconstructed)
        kl_loss = self.kl_loss(mu, logvar)
        return recon_loss + self.beta * kl_loss

class DEC(nn.Module):
    """
    Deep Embedded Clustering (DEC) model
    """
    None

