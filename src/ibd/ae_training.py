from ibd.config import SEED, set_seed, PROJECT_ROOT, get_device
from ibd.ae_models import AE, DAE, VAE, DEC

import torch
from torch.utils.data import DataLoader

import numpy as np
set_seed()
device = get_device()

def train_model(
        train: DataLoader,
        val: DataLoader,
        input_dim,
        hidden_dims,
        latent_dim,
        dropout,
        lr,
        model_type,
        beta,
        epochs = 100,
        patience = 10,
        show_info = True
):
    """
    Train the specified autoencoder model (AE, DAE, VAE, DEC) on the given data.

    Parameters
    ----------
        train (DataLoader):
            DataLoader for the training dataset.
        val (DataLoader):
            DataLoader for the validation dataset.
        input_dim (int):
            Dimensionality of the input data.
        hidden_dims (list):
            List of hidden layer dimensions.
        latent_dim (int):
            Dimensionality of the latent space.
        dropout (float):
            Dropout rate for regularization.
        lr (float):
            Learning rate for the optimizer.
        model_type (str):
            Type of autoencoder ('AE', 'DAE', 'VAE', 'DEC').
        beta (float):
            Weight for KL divergence in VAE loss (if applicable).
        epochs (int):
            Number of training epochs.
        patience (int):
            Number of epochs to wait for early stopping.

    Returns
    -------
        model (torch.nn.Module):
            Trained autoencoder model.
    """

    if model_type == 'AE':
        model = AE(input_dim, hidden_dims, latent_dim, dropout).to(device)
    elif model_type == 'DAE':
        model = DAE(input_dim, hidden_dims, latent_dim, dropout, noise_factor=0.3).to(device)
    elif model_type == 'VAE':
        model = VAE(input_dim, hidden_dims, latent_dim, dropout, beta=1.0).to(device)
    elif model_type == 'BetaVAE':
        model = VAE(input_dim, hidden_dims, latent_dim, dropout, beta=beta).to(device)
    elif model_type == 'DEC':
        model = DEC(input_dim, hidden_dims, latent_dim, dropout).to(device)
    else:
        raise ValueError(f"Invalid model_type: {model_type}. Choose from 'AE', 'DAE', 'VAE', 'DEC'.")


    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for batch in train:
            batch = batch.to(device)
            optimizer.zero_grad()
            if model_type in ['VAE', 'BetaVAE']:
                x_reconstructed, mu, logvar, z = model(batch)
                loss = model.loss(batch, x_reconstructed, mu, logvar)
            elif model_type == 'DAE':
                x_reconstructed, z = model(batch, training=True)
                loss = model.loss(batch, x_reconstructed)
            else:
                x_reconstructed, z = model(batch)
                loss = model.loss(batch, x_reconstructed)

            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train.dataset)

        # Validation
        # BatchNorm with single samples
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val:
                if model_type in ['VAE', 'BetaVAE']:
                    x_reconstructed, mu, logvar, z = model(batch)
                    loss = model.loss(batch, x_reconstructed, mu, logvar)
                elif model_type == 'DAE':
                    x_reconstructed, z = model(batch, training=False)
                    loss = model.loss(batch, x_reconstructed)
                else:
                    x_reconstructed, z = model(batch)
                    loss = model.loss(batch, x_reconstructed)

                val_loss += loss.item()

        val_loss /= len(val.dataset)

        if show_info:
            print(f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = model.state_dict()  # Save the best model state
        else:
            patience_counter += 1

        if patience_counter >= patience:
            if show_info:
                print(f"Early stopping at epoch {epoch+1}")
            break

    # Load the best model state before returning
    model.load_state_dict(best_model_state)

    return model, best_val_loss

def get_latent_space(model, X) -> np.ndarray:
    """
    Get the latent representations from the trained model.

    Parameters
    ----------
        model (torch.nn.Module):
            Trained autoencoder model.
        X (torch.Tensor):
            Input data for which to obtain latent representations.
    Returns
    -------
        latent_representations (np.ndarray):
            Latent representations of the input data.
    """
    model.eval()
    with torch.no_grad():
        if isinstance(model, VAE):
            x_reconstructed, mu, logvar, z = model(X)
        elif isinstance(model, DAE):
            x_reconstructed, z = model(X, training=False)
        else:
            x_reconstructed, z = model(X)
    print(f"Latent space shape: {z.shape}")
    return z.cpu().numpy()