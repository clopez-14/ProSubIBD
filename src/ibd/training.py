from ibd.config import set_seed, DEVICE, SEED
from ibd.models import (AE, DAE, VAE, BetaVAE, BatchVAE,
                        ProtVGAE, AttEncoder, ARVGA, ARGA)


import torch
from torch_geometric.data import Data
from torch_geometric.utils import negative_sampling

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

        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1} for final model refit")
            break

    return model

def get_gnn(model_type: str, in_dim: int, hidden_dims: list, latent_dim: int, 
                  heads: int, dropout: float, discriminator_hidden_dim: int) -> torch.nn.Module:

    if model_type == "VGAE":
        encoder = AttEncoder(in_dim=in_dim, hidden_dims=hidden_dims, latent_dim=latent_dim,
                            heads=heads, dropout=dropout, variational=True)
        model = ProtVGAE(encoder=encoder, decoder=None, variational = True)

    elif model_type == "ARVGA":
        model = ARVGA(in_dim=in_dim, hidden_dims=hidden_dims, latent_dim=latent_dim, variational=True,
                      heads=heads, dropout=dropout, discriminator_hidden_dim=discriminator_hidden_dim)

    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    
    return model


def run_epoch_gnn(model, x, message_edge_index, pos_edge_index, neg_edge_index, 
                  optimizer, disc_optimizer=None, is_training=True, beta=1.0, n_disc_steps=5):

    model.train() if is_training else model.eval()
    num_nodes = x.size(0)

    model = model.to(DEVICE)
    x = x.to(DEVICE)
    message_edge_index = message_edge_index.to(DEVICE)
    pos_edge_index = pos_edge_index.to(DEVICE)
    if neg_edge_index is not None:
        neg_edge_index = neg_edge_index.to(DEVICE)

    if isinstance(model, ARGA):
        if is_training:
            if hasattr(model, 'kl_loss'):
                z, mu, logstd = model(x, message_edge_index) 
            else:
                z = model(x, message_edge_index)

            for _ in range(n_disc_steps):
                disc_optimizer.zero_grad()
                model.discriminator_loss(z).backward(retain_graph=True)
                disc_optimizer.step()

            optimizer.zero_grad()
            recon_loss = model.recon_loss(z, pos_edge_index, num_nodes)
            kl_loss = model.kl_loss() if isinstance(model, ARVGA) else torch.tensor(0.0, device=DEVICE)
            loss = recon_loss + beta * kl_loss
            loss += model.generator_loss(z)  # Add generator loss for ARGA
            loss.backward()
            optimizer.step()
        else:
            with torch.no_grad():
                z, mu, logstd = model(x, message_edge_index)
                recon_loss = model.recon_loss(z, pos_edge_index, num_nodes)
                kl_loss = model.kl_loss() if isinstance(model, ARVGA) else torch.tensor(0.0, device=DEVICE)
                loss = recon_loss + beta * kl_loss

    elif isinstance(model, ProtVGAE):
        context = torch.enable_grad() if is_training else torch.no_grad()
        with context:
            if is_training:
                optimizer.zero_grad()
            if model.variational:
                z, mu, logstd, attn_weights = model(x, message_edge_index)
            else:
                z, attn_weights = model(x, message_edge_index)
            recon_loss = model.recon_loss(z, pos_edge_index)
            kl_loss = model.kl_loss() if model.variational else torch.tensor(0.0, device=DEVICE)

            loss = recon_loss + beta * kl_loss

            if is_training:
                loss.backward()
                optimizer.step()

    with torch.no_grad():
        if neg_edge_index is None:
            neg_edge_index = negative_sampling(pos_edge_index, num_nodes, num_neg_samples=pos_edge_index.size(1))

    auc, ap = model.test(z.detach(), pos_edge_index, neg_edge_index)

    return loss.item(), recon_loss.item(), kl_loss.item(), auc, ap

def train_model_gnn(model_type, x, fold_splits, in_dim, hidden_dims, latent_dim, heads,
                    dropout, lr, beta, n_disc_steps, discriminator_hidden_dim, disc_lr, 
                    epochs, patience, show_info=False):
    """
    Train a GNN model (ProtVGAE or ARVGA) using the provided data and hyperparameters.

    Parameters
    ----------
        model_type: str, type of GNN model ('ProtVGAE' or 'ARVGA')
        x: torch.Tensor, input node features
        fold_splits: list of tuples, each containing (train_edge_index, val_edge_index, test_edge_index)
        in_dim: int, input feature dimension
        hidden_dims: list of int, hidden layer dimensions
        latent_dim: int, latent space dimension
        heads: int, number of attention heads (for ProtVGAE)
        dropout: float, dropout rate
        lr: float, learning rate
        beta: float, weight for KL divergence loss
        n_disc_steps: int, number of discriminator steps per epoch (for ARGA/ARVGA)
        discriminator_hidden_dim: int, hidden dimension for the discriminator (for ARGA/ARVGA)
        epochs: int, maximum number of training epochs
        patience: int, early stopping patience
        show_info: bool, whether to print training progress

    Returns
    -------
        best_model_params: dict containing the best hyperparameters and their corresponding metrics
    """
    set_seed()  # Ensure reproducibility for each fold

    fold_val_losses = []

    for fold_idx, fold in enumerate(fold_splits):
        torch.manual_seed(SEED + fold_idx)  # Ensure reproducibility for each fold
        np.random.seed(SEED + fold_idx)

        if show_info:
            print(f"Training on fold {fold_idx + 1}/{len(fold_splits)}")
        
        model = get_gnn(model_type, in_dim, hidden_dims, latent_dim, heads, dropout, discriminator_hidden_dim).to(DEVICE)
        model = model.to(DEVICE)
        x = x.to(DEVICE)
        if model_type == "ARVGA" or model_type == "ARGA":
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            disc_optimizer = torch.optim.Adam(model.discriminator.parameters(), lr=disc_lr)
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            disc_optimizer = None

        patience_counter = 0
        best_val_loss_fold = float('inf')

        for epoch in range(epochs):
            run_epoch_gnn(model, x, fold['train_edge_index'], fold['train_edge_index'], None, optimizer, disc_optimizer, is_training=True, beta=beta, n_disc_steps=n_disc_steps)

            val_loss, *_ = run_epoch_gnn(model, x, fold['train_edge_index'], fold['val_pos_edge_index'], fold['val_neg_edge_index'], optimizer, disc_optimizer, is_training=False, beta=beta, n_disc_steps=n_disc_steps)

            if val_loss < best_val_loss_fold:
                best_val_loss_fold = val_loss
                patience_counter = 0

            else:
                patience_counter += 1

            if patience_counter >= patience:
                if show_info:
                    print(f"Early stopping at epoch {epoch} for fold {fold_idx} with best val loss: {best_val_loss_fold:.4f}")
                break

        fold_val_losses.append(best_val_loss_fold)

        if show_info:
            print(f"Fold {fold_idx + 1} - Best Validation Loss: {best_val_loss_fold:.4f}")

    if show_info:
        print(f"5-Fold CV: Mean Validation Loss across folds: {np.mean(fold_val_losses):.4f} +/- {np.std(fold_val_losses):.4f}")

    return np.mean(fold_val_losses), np.std(fold_val_losses)


def refit_final_gnn(model_type, train_data, in_dim, best_params, epochs=100, patience=10):
    set_seed()  # Ensure reproducibility for final model training

    model = get_gnn(model_type, in_dim, best_params['hidden_dims'], best_params['latent_dim'],
                          best_params['heads'], best_params['dropout'], best_params.get('discriminator_hidden_dim')).to(DEVICE)
    model = model.to(DEVICE)
    train_data = train_data.to(DEVICE)
    if model_type in ['ARVGA', 'ARGA']:
        optimizer = torch.optim.Adam(model.parameters(), lr=best_params['lr'])
        disc_optimizer = torch.optim.Adam(model.discriminator.parameters(), lr=best_params['disc_lr'])

    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=best_params['lr'])
        disc_optimizer = None

    all_pos_edges = train_data.pos_edge_label_index

    model.train()

    patience_counter = 0
    best_val_loss = float('inf')

    for epoch in range(epochs):
        val_loss, *_ = run_epoch_gnn(model, train_data.x, all_pos_edges, all_pos_edges, None, 
                      optimizer, disc_optimizer,
                      is_training=True, 
                      beta=best_params.get('beta', 1.0), 
                      n_disc_steps=best_params.get('n_disc_steps', 1))
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch} for final model training with best val loss: {best_val_loss:.4f}")
            break

    return model

def test_gnn(model, test_data, beta=None):
    model = model.to(DEVICE)
    test_data = test_data.to(DEVICE)
    model.eval()
    with torch.no_grad():
        loss, recon_loss, kl_loss, test_auc, test_ap = run_epoch_gnn(model, test_data.x, 
                                                                     test_data.edge_index,
                                                                    test_data.pos_edge_label_index,
                                                                    test_data.neg_edge_label_index,
                                                                    beta = beta,
                                                                    optimizer=None, disc_optimizer=None,
                                                                    is_training=False)
    print(f"Test -- Loss: {loss:.4f} | Recon: {recon_loss:.4f} | KL: {kl_loss:.4f} | AUC: {test_auc:.4f} | AP: {test_ap:.4f}")
    return loss, recon_loss, kl_loss, test_auc, test_ap


def get_gnn_latent_space(model, x, edge_index):
    """
    Deterministic full-cohort embedding
    Use mu (not a stochastic z-sample)
    
    """
    model = model.to(DEVICE)
    x = x.to(DEVICE)
    edge_index = edge_index.to(DEVICE)
    model.eval()
    with torch.no_grad():
        if isinstance(model, ProtVGAE):
            mu, logstd, attn_weights = model.encode(x, edge_index)
            z = mu  # Use deterministic latent representation for evaluation
            return z.cpu().numpy(), attn_weights
        elif isinstance(model, ARVGA):
            mu, logstd = model.encode(x, edge_index)
            z = mu  # Use deterministic latent representation for evaluation
            return z.cpu().numpy(), None
        else:
            raise NotImplementedError(f"Latent space extraction not implemented for model type: {type(model)}")

"""
OLD FUNCTIONS (when not using optuna for hyperparameter tuning) - kept for reference
"""

def train_vgae(model: torch.nn.Module,
          beta: float,
          optimizer: torch.optim.Optimizer,
          train_data: Data) -> tuple:
    """
    Single training step (epoch)

    Parameters:
    model (torch.nn.Module)
    beta (float): Weight for KL divergence loss (0.0 for GAE / models with no variational component).
    optimizer (torch.optim.Optimizer): Optimizer for updating model parameters.
    train_data (Data): PyTorch Geometric Data object containing training edges and node features.

    Returns:
    tuple: Tuple containing total training loss + loss components (reconstruction loss, KL divergence loss) and attention weights (if applicable).
    """

    model = model.to(DEVICE)
    train_data = train_data.to(DEVICE)

    model.train()
    optimizer.zero_grad()

    if isinstance(model, ProtVGAE):
        z, mu, logstd, attn_weights = model(train_data.x, train_data.edge_index)
    else:
        raise NotImplementedError("Only VGAE is currently supported for training.")

    # below is currently only used for ProtVGAE
    recon_loss = model.recon_loss(z, train_data.edge_index)

    if model.variational:
        kl_loss = model.kl_loss()
    else:
        kl_loss = torch.tensor(0.0, device=DEVICE)

    loss = recon_loss + beta * kl_loss

    loss.backward()
    optimizer.step()

    return loss.item(), kl_loss.item(), attn_weights


def test_vgae(model: torch.nn.Module, test_data: Data) -> tuple:
    """
    Evaluate the model on the test set and compute AUC and AP.

    Parameters:
    model (torch.nn.Module
    test_data (Data): PyTorch Geometric Data object containing test edges and node features.

    Returns:
    tuple: Tuple containing test AUC and test AP.
    """
    model.to(DEVICE)
    test_data = test_data.to(DEVICE)

    model.eval()
    
    with torch.no_grad():
        if isinstance(model, ProtVGAE):
            if model.variational:
                mu, logstd, attn_weights = model.encode(test_data.x, test_data.edge_index)
                z = mu # use deterministic latent representation for evaluation
            else:
                z, attn_weights = model.encode(test_data.x, test_data.edge_index)
        else:
            raise NotImplementedError("Only ProtVGAE is currently supported for testing.")
        
        # had problems with z containing NaN values, so added check for that
        # if z contains NaN values, return 0.0 for both metrics and print warning
        if torch.isnan(z).any():
            # print("Warning: NaN values found in latent representations. Returning 0.0 for both AUC and AP.")
            test_auc, test_ap = 0.0, 0.0
        else:
            test_auc, test_ap = model.test(z, 
                                        test_data.pos_edge_label_index, 
                                        test_data.neg_edge_label_index)

    if isinstance(model, ProtVGAE):
        return test_auc, test_ap, z, attn_weights
    else: 
        return test_auc, test_ap, z