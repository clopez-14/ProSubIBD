from ibd.config import SEED, set_seed, PROJECT_ROOT, DEVICE
from ibd.ae_models import AE, DAE, VAE, BetaVAE, BatchVAE, DEC

import torch
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

import numpy as np

set_seed()

def get_model(model_type, input_dim, hidden_dims, latent_dim, dropout, beta=1.0, noise_factor=0.3, n_batches=None, mmd_weight=1.0):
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
        model = AE(input_dim, hidden_dims, latent_dim, dropout).to(DEVICE)
    elif model_type == 'DAE':
        model = DAE(input_dim, hidden_dims, latent_dim, dropout, noise_factor=noise_factor).to(DEVICE)
    elif model_type == 'VAE':
        model = VAE(input_dim, hidden_dims, latent_dim, dropout).to(DEVICE)
    elif model_type == 'BetaVAE':
        model = BetaVAE(input_dim, hidden_dims, latent_dim, dropout, beta=beta).to(DEVICE)
    elif model_type == 'BatchVAE':
        model = BatchVAE(input_dim, hidden_dims, latent_dim, n_batches, dropout, beta=beta, mmd_weight=mmd_weight).to(DEVICE)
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
    recon_loss_total = 0.0
    kl_loss_total = 0.0
    mmd_loss_total = 0.0  # For BatchVAE

    context = torch.enable_grad() if is_training else torch.no_grad()
    with context:

        if isinstance(model, BatchVAE):
            for xb, bb in data_loader:
                xb = xb.to(DEVICE)
                bb = bb.to(DEVICE)

                if is_training:
                    optimizer.zero_grad()

                x_reconstructed, mu, logvar, z = model(xb, bb)
                batch_labels = bb.argmax(dim=1).cpu().numpy()  # Convert one-hot to class labels for AUC calculation
                loss, recon_loss, kl_loss, mmd_loss = model.loss(xb, x_reconstructed, mu, logvar, batch_labels=batch_labels)

                # add penalty if latent space predicts batch

                if is_training:
                    loss.backward()
                    optimizer.step()

                total_loss += loss.item() * xb.size(0)
                n_samples += xb.size(0)
                recon_loss_total += recon_loss.item() * xb.size(0)
                kl_loss_total += kl_loss.item() * xb.size(0) 
                mmd_loss_total += mmd_loss.item() * xb.size(0)

        else:
            for xb, _ in data_loader:
                xb = xb.to(DEVICE)

                if is_training:
                    optimizer.zero_grad()

                if isinstance(model, VAE): # VAE and BetaVAE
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

                if isinstance(model, VAE):
                    recon_loss_total += recon_loss.item() * xb.size(0)
                    kl_loss_total += kl_loss.item() * xb.size(0)

    mean_loss = total_loss / n_samples if n_samples > 0 else 0
    if isinstance(model, (VAE, BetaVAE)):
        mean_recon_loss = recon_loss_total / n_samples if n_samples > 0 else 0
        mean_kl_loss = kl_loss_total / n_samples if n_samples > 0 else 0
        if isinstance(model, BatchVAE):
            mean_mmd_loss = mmd_loss_total / n_samples if n_samples > 0 else 0
            return mean_loss, mean_recon_loss, mean_kl_loss, mean_mmd_loss
        else:
            return mean_loss, mean_recon_loss, mean_kl_loss, None

    else:
        return mean_loss, None, None, None  # For AE and DAE, return None for recon_loss and kl_loss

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
        mmd_weight=1.0,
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
    torch.manual_seed(SEED) # needs local seed for each fold to ensure reproducibility
    np.random.seed(SEED)

    fold_val_losses = []  # Store validation losses for each fold
    fold_model_states = []  # Store 'best' model states for each fold

    pooled_mu, pooled_batch = [], []  # for batch-AUC diagnostic

    for fold_idx, (train_loader, val_loader) in enumerate(fold_loaders):

        # local seed for each fold to ensure reproducibility
        # different folds should have different seeds to ensure different initializations
        torch.manual_seed(SEED + fold_idx)
        np.random.seed(SEED + fold_idx)
        model = get_model(model_type, input_dim, hidden_dims, latent_dim, dropout, beta=beta, noise_factor=noise_factor, n_batches=n_batches, mmd_weight=mmd_weight)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        patience_counter = 0
        best_val_loss_fold = float('inf')
        best_model_state_fold = model.state_dict()  # Store the best model state for this fold

        if show_info:
            print(f"Training on fold {fold_idx + 1}/{len(fold_loaders)}")

        for epoch in range(epochs):
            train_loss, train_recon_loss, train_kl_loss, train_mmd_loss = run_epoch(model, train_loader, optimizer, is_training=True)
            val_loss, val_recon_loss, val_kl_loss, val_mmd_loss = run_epoch(model, val_loader, optimizer, is_training=False)

            if val_loss < best_val_loss_fold:
                best_val_loss_fold = val_loss
                best_model_state_fold = model.state_dict()  # Save the best model state for this fold
                patience_counter = 0  # Reset patience counter if validation loss improves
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

        if model_type in ['BatchVAE']:
            # store this fold's val-set latent representations for batch-AUC diagnostic
            model.load_state_dict(best_model_state_fold)  # Load the best model state for this fold
            model.eval()
            with torch.no_grad():
                for xb, bb in val_loader:
                    xb = xb.to(DEVICE)
                    bb = bb.to(DEVICE) if bb is not None else None

                    z = get_latent_space(model, xb, bb)

                    pooled_mu.append(z)
                    pooled_batch.append(bb.argmax(dim=1).cpu().numpy())  # Store batch info for AUC calculation
                    
    mean_val_loss = np.mean(fold_val_losses)
    std_val_loss = np.std(fold_val_losses)
    best_fold_idx = np.argmin(fold_val_losses)

    if show_info:
        print(f"5-Fold CV: Mean Validation Loss across folds: {mean_val_loss:.4f} +/- {std_val_loss:.4f}")

    # load the best model state from the fold with the lowest validation loss
    best_model = get_model(model_type, input_dim, hidden_dims, latent_dim, dropout, beta=beta, noise_factor=noise_factor, n_batches=n_batches, mmd_weight=mmd_weight)
    best_model.load_state_dict(fold_model_states[best_fold_idx])
    best_model.to(DEVICE)

    # pooled batch-AUC 
    batch_auc = None
    if pooled_mu:
        X_pooled = np.vstack(pooled_mu)
        y_pooled = np.hstack(pooled_batch)
        if len(np.unique(y_pooled)) > 1:  # Ensure there are at least two classes for AUC calculation
            clf = LogisticRegression(max_iter=1000)
            auc_scores = cross_val_score(clf, X_pooled, y_pooled, cv=5, scoring='roc_auc')
            batch_auc = np.mean(auc_scores)

    if show_info:
        print(f"Batch-AUC across folds: {batch_auc:.4f}" if batch_auc is not None else "N/A - only for BatchVAE")

    return best_model, mean_val_loss, std_val_loss, batch_auc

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
            mu, _ = model.encode(X, B)
            return mu.cpu().numpy()  # Return the mean of the latent distribution
        elif isinstance(model, VAE):
            h = model.encoder(X)
            return model.fc_mu(h).cpu().numpy()  # Return the mean of the latent distribution
        elif isinstance(model, DAE):    
            z = model.encode(X, training=False)
            return z.cpu().numpy()
        elif isinstance(model, AE):
            z = model.encoder(X)
            return z.cpu().numpy()
        else:
            raise ValueError("Unsupported model type for latent space extraction.")


def refit_final_model(
        model_type,
        trainval_loader,
        input_dim,
        hidden_dims,
        latent_dim,
        dropout,
        beta,
        noise_factor,
        n_batches,
        mmd_weight=1.0,
        epochs=100,
        lr=0.001,
        patience=10
):
    """
    Refit the final model using the best hyperparameters on the combined training and validation data.

    Parameters
    ----------
        model_type (str):
            Type of autoencoder model ('AE', 'DAE', 'VAE', 'BetaVAE', 'BatchVAE').
        input_dim (int):
            Input dimension of the data.
        hidden_dims (list):
            List of hidden layer dimensions.
        latent_dim (int):
            Dimension of the latent space.
        dropout (float):
            Dropout rate for regularization.
        beta (float):
            Coefficient for KL divergence in the loss function (only for BetaVAE and BatchVAE).
        noise_factor (float):
            Noise factor for DAE (only for DAE).
        n_batches (int):
            Number of unique batches (only for BatchVAE).
        mmd_weight (float):
            Weight for the MMD loss in the loss function (only for BatchVAE).
        fold_loaders (list):
            List of DataLoader objects for each fold in cross-validation.
        epochs (int):
            Number of training epochs.
        lr (float):
            Learning rate for the optimizer.
    Returns
    -------
        best_model (torch.nn.Module):
            The refitted model with the best hyperparameters.
        mean_val_loss (float):
            Mean validation loss across folds.
        std_val_loss (float):
            Standard deviation of validation loss across folds.
    """
    torch.manual_seed(SEED) # needs local seed for each fold to ensure reproducibility
    np.random.seed(SEED)

    model = get_model(model_type, input_dim, hidden_dims, latent_dim, dropout, beta=beta, noise_factor=noise_factor, n_batches=n_batches, mmd_weight=mmd_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)  

    model.train()

    patience_counter = 0
    best_loss = float('inf')
    for epoch in range(epochs):
        total_loss, recon_loss, kl_loss, mmd_loss = run_epoch(model, trainval_loader, optimizer, is_training=True)

        if total_loss < best_loss:
            best_loss = total_loss
            best_model_state = model.state_dict()  # Save the best model state
            patience_counter = 0  # Reset patience counter if validation loss improves
        else:
            patience_counter += 1

    return model