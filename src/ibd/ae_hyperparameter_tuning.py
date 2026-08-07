"""
Hyperparameter tuning AE models and training pipeline for IBDome proteomics data.
"""

from ibd.config import set_seed
from ibd.ae_training import train_model

from torch.utils.data import DataLoader
import itertools

set_seed()


def tune_hyperparameters(
        train_dl: DataLoader,
        val_dl: DataLoader,
        input_dim: int,
        param_grid: dict,
        model_type: str,
        epochs: int = 100,
        patience: int = 10,
        show_info: bool = False
):
    """
    Function to tune hyperparameters for AE models.
    """
    best_model = None
    best_model_params = None
    best_val_loss = float('inf')

    combinations = list(itertools.product(*param_grid.values()))

    for latent_dim, hidden_dims, dropout, lr, beta, noise_factor in combinations:
        # skip invalid combinations for AE, VGAE, BetaVAE
        if model_type in ['AE', 'DAE', 'VAE'] and noise_factor != 0.3:
            continue
        # skip invalid combinations for AE DAE 
        if model_type in ['AE', 'DAE', 'VAE'] and beta != 1:
            continue
        # if final hidden layer is smaller than latent dim, skip
        if hidden_dims[-1] < latent_dim:
            continue

        # if first hidden layer is greater than input dim, skip
        if hidden_dims[0] > input_dim:
            continue

        post_training_model, val_loss = train_model(
            train=train_dl,
            val=val_dl,
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            latent_dim=latent_dim,
            dropout=dropout,
            lr=lr,
            model_type=model_type,
            beta=beta,
            epochs=epochs,
            patience=patience,
            show_info=show_info
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_params = {
                'latent_dim': latent_dim,
                'hidden_dims': hidden_dims,
                'dropout': dropout,
                'lr': lr,
                'beta': beta,
                'noise_factor': noise_factor
            }
            best_model = post_training_model

    return best_model