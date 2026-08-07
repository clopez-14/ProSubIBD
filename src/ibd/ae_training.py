from ibd.config import SEED, set_seed, PROJECT_ROOT, get_device
from ibd.ae_models import AE, DAE, VAE, BetaVAE, BatchVAE, DEC

import torch
from torch.utils.data import DataLoader

import numpy as np
set_seed()
device = get_device()

def train_model(
        train_loader: DataLoader,
        val_loader: DataLoader,
        input_dim,
        hidden_dims,
        latent_dim,
        dropout,
        lr,
        model_type,
        beta,
        n_batches=None,
        epochs = 100,
        patience = 10,
        show_info = True
):
    """
    Train the specified autoencoder model (AE, DAE, VAE, DEC) on the given data.

    Parameters
    ----------
        train_loader (DataLoader):
            DataLoader for the training dataset.
        val_loader (DataLoader):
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
            Type of autoencoder ('AE', 'DAE', 'VAE', 'BetaVAE', 'BatchVAE', 'DEC').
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
        model = VAE(input_dim, hidden_dims, latent_dim, dropout).to(device)
    elif model_type == 'BetaVAE':
        model = BetaVAE(input_dim, hidden_dims, latent_dim, dropout, beta=beta).to(device)
    elif model_type == 'BatchVAE':
        model = BatchVAE(input_dim, hidden_dims, latent_dim, n_batches, dropout, beta=beta).to(device)
    elif model_type == 'DEC':
        model = DEC(input_dim, hidden_dims, latent_dim, dropout).to(device)
    else:
        raise ValueError(f"Invalid model_type: {model_type}. Choose from 'AE', 'DAE', 'VAE', 'BetaVAE', 'BatchVAE', 'DEC'.")


    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for (xb, bb) in train_loader:
            xb = xb.to(device)
            bb = bb.to(device)
            optimizer.zero_grad()
            if model_type in ['VAE', 'BetaVAE']:
                x_reconstructed, mu, logvar, z = model(xb)
                loss = model.loss(xb, x_reconstructed, mu, logvar)
            elif model_type == 'DAE':
                x_reconstructed, z = model(xb, training=True)
                loss = model.loss(xb, x_reconstructed)

            elif model_type == 'BatchVAE':
                x_reconstructed, mu, logvar, z = model(xb, bb)
                loss = model.loss(xb, x_reconstructed, mu, logvar)
            else:
                x_reconstructed, z = model(xb)
                loss = model.loss(xb, x_reconstructed)

            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader.dataset)

        # Validation
        # BatchNorm with single samples
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for (xb, bb) in val_loader:
                xb = xb.to(device)
                bb = bb.to(device)
                if model_type in ['VAE', 'BetaVAE']:
                    x_reconstructed, mu, logvar, z = model(xb)
                    loss = model.loss(xb, x_reconstructed, mu, logvar)
                elif model_type == 'DAE':
                    x_reconstructed, z = model(xb, training=False)
                    loss = model.loss(xb, x_reconstructed)
                elif model_type == 'BatchVAE':
                    x_reconstructed, mu, logvar, z = model(xb, bb)
                    loss = model.loss(xb, x_reconstructed, mu, logvar)
                else:
                    x_reconstructed, z = model(xb)
                    loss = model.loss(xb, x_reconstructed)

                val_loss += loss.item()

        val_loss /= len(val_loader.dataset)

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

def get_latent_space(model, X, B) -> np.ndarray:
    """
    Get the latent representations from the trained model.

    Parameters
    ----------
        model (torch.nn.Module):
            Trained autoencoder model.
        X (torch.Tensor):
            Input data for which to obtain latent representations.
        B (torch.Tensor, optional):
            Batch information for the input data.
    Returns
    -------
        latent_representations (np.ndarray):
            Latent representations of the input data.
    """
    model.eval()
    mu = None  # Initialize mu to None for non-VAE models
    with torch.no_grad():
        if isinstance(model, BatchVAE):
            if B is None:
                raise ValueError("Batch information must be provided for BatchVAE.")
            x_reconstructed, mu, logvar, z = model(X, B)
        elif isinstance(model, VAE):
            x_reconstructed, mu, logvar, z = model(X)
        elif isinstance(model, DAE):
            x_reconstructed, z = model(X, training=False)
        elif isinstance(model, AE):
            x_reconstructed, z = model(X)
        else:
            raise ValueError("Unsupported model type for latent space extraction.")
        
    if mu is not None: # returns encoder's deterministic output for VAE and variations
        print(f"Latent space shape: {mu.shape}")
        return mu.cpu().numpy()
    else:
        print(f"Latent space shape: {z.shape}")
        return z.cpu().numpy()