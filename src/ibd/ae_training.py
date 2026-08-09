from ibd.config import SEED, set_seed, PROJECT_ROOT, get_device
from ibd.ae_models import AE, DAE, VAE, BetaVAE, BatchVAE, DEC

import torch
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

import numpy as np
set_seed()
device = get_device()

def get_model(model_type, input_dim, hidden_dims, latent_dim, dropout, beta=1.0, noise_factor=0.3, n_batches=None):
    """
    Get the specified autoencoder model (AE, DAE, VAE, DEC).

    Parameters
    ----------
        model_type (str):
            Type of autoencoder ('AE', 'DAE', 'VAE', 'BetaVAE', 'BatchVAE', 'DEC').
        input_dim (int):
            Dimensionality of the input data.
        hidden_dims (list):
            List of hidden layer dimensions.
        latent_dim (int):
            Dimensionality of the latent space.
        dropout (float):
            Dropout rate for regularization.
        beta (float):
            Weight for KL divergence in VAE loss (if applicable).
        n_batches (int, optional):
            Number of batches for BatchVAE (if applicable).

    Returns
    -------
        model (torch.nn.Module):
            Initialized autoencoder model.
    """

    if model_type == 'AE':
        model = AE(input_dim, hidden_dims, latent_dim, dropout).to(device)
    elif model_type == 'DAE':
        model = DAE(input_dim, hidden_dims, latent_dim, dropout, noise_factor=noise_factor).to(device)
    elif model_type == 'VAE':
        model = VAE(input_dim, hidden_dims, latent_dim, dropout).to(device)
    elif model_type == 'BetaVAE':
        model = BetaVAE(input_dim, hidden_dims, latent_dim, dropout, beta=beta).to(device)
    elif model_type == 'BatchVAE':
        model = BatchVAE(input_dim, hidden_dims, latent_dim, n_batches, dropout, beta=beta).to(device)
    else:
        raise ValueError(f"Invalid model_type: {model_type}. Choose from 'AE', 'DAE', 'VAE', 'BetaVAE', 'BatchVAE'.")

    return model

def run_epoch(model, data_loader, optimizer, is_training=True):
    """
    Run a single epoch of training or validation.

    Parameters
    ----------
        model (torch.nn.Module):
            The autoencoder model to train or validate.
        data_loader (torch.utils.data.DataLoader):
            DataLoader for the training or validation data.
        optimizer (torch.optim.Optimizer):
            Optimizer for updating model parameters (only used during training).
        is_training (bool):
            Flag indicating whether to run in training mode (True) or validation mode (False).

    Returns
    -------
        avg_loss (float):
            Average loss over the epoch.
    """

    model.train() if is_training else model.eval()
    total_loss = 0.0
    n_samples = 0

    context = torch.enable_grad() if is_training else torch.no_grad()
    with context:
        for xb, bb in data_loader:
            xb = xb.to(device)
            bb = bb.to(device)

            if is_training:
                optimizer.zero_grad()

            # this order since BatchVAE is a subclass of VAE and DAE is a subclass of AE
            if isinstance(model, BatchVAE):
                x_reconstructed, mu, logvar, z = model(xb, bb)
                loss, recon_loss, kl_loss = model.loss(xb, x_reconstructed, mu, logvar)
            elif isinstance(model, VAE): # VAE and BetaVAE
                x_reconstructed, mu, logvar, z = model(xb)
                loss, recon_loss, kl_loss = model.loss(xb, x_reconstructed, mu, logvar)

            elif isinstance(model, DAE):
                x_reconstructed, z = model(xb, training=is_training)
                loss = model.loss(xb, x_reconstructed)
            else:  # AE 
                x_reconstructed, z = model(xb)
                loss = model.loss(xb, x_reconstructed)

            if is_training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * xb.size(0)
            n_samples += xb.size(0)

    return total_loss / n_samples if n_samples > 0 else 0 # normalised loss for training and validation

def train_model(
        model_type: str,
        fold_loaders: list,
        input_dim,
        hidden_dims,
        latent_dim,
        dropout,
        lr,
        beta,
        noise_factor,
        n_batches=None,
        epochs = 100,
        patience = 10,
        show_info = True
):
    """
    Train the specified autoencoder model (AE, DAE, VAE, DEC) on the given data.

    Parameters
    ----------
        fold_loaders (list):
            List of DataLoader objects for each fold in cross-validation.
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

    


    best_model_state = None # from best model across folds
    best_val_loss = float('inf') # from best model across folds
    total_val_loss = 0.0 # 

    fold_val_losses = []  # Store validation losses for each fold
    fold_model_states = []  # Store 'best' model states for each fold

    for fold_idx, (train_loader, val_loader) in enumerate(fold_loaders):
        model = get_model(model_type, input_dim, hidden_dims, latent_dim, dropout, beta=beta, noise_factor=noise_factor, n_batches=n_batches)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        patience_counter = 0
        best_val_loss_fold = float('inf')
        best_model_state_fold = model.state_dict()  # Store the best model state for this fold

        if show_info:
            print(f"Training on fold {fold_idx + 1}/{len(fold_loaders)}")

        for epoch in range(epochs):
            train_loss = run_epoch(model, train_loader, optimizer, is_training=True)
            val_loss = run_epoch(model, val_loader, optimizer, is_training=False)

            if val_loss < best_val_loss_fold:
                best_val_loss_fold = val_loss
                best_model_state_fold = model.state_dict()  # Save the best model state for this fold
            else:
                patience_counter += 1


            if patience_counter >= patience:
                if show_info:
                    print(f"Early stopping at epoch {epoch+1} for fold {fold_idx + 1}")
                break

        fold_val_losses.append(best_val_loss_fold) # best validation loss for this fold
        fold_model_states.append(best_model_state_fold) # best model state for this fold

        if show_info:
            print(f"Fold {fold_idx + 1} - Best Validation Loss: {best_val_loss_fold:.4f}")

    mean_val_loss = np.mean(fold_val_losses)
    std_val_loss = np.std(fold_val_losses)
    best_fold_idx = np.argmin(fold_val_losses)

    if show_info:
        print(f"5-Fold CV: Mean Validation Loss across folds: {mean_val_loss:.4f} +/- {std_val_loss:.4f}")

    # load the best model state from the fold with the lowest validation loss
    best_model = get_model(model_type, input_dim, hidden_dims, latent_dim, dropout, beta=beta, noise_factor=noise_factor, n_batches=n_batches)
    best_model.load_state_dict(fold_model_states[best_fold_idx])
    best_model.to(device)
    return best_model, mean_val_loss, std_val_loss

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