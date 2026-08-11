"""
Hyperparameter tuning AE models and training pipeline for IBDome proteomics data.
"""

from ibd.config import set_seed
from ibd.ae_training import train_model

from torch.utils.data import DataLoader
import itertools

set_seed()


def tune_hyperparameters(
        model_type: str,
        fold_loaders: list,
        n_batches: int,
        input_dim: int,
        param_grid: dict,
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

    n_combinations = len(combinations)
    print(f"Total hyperparameter combinations to evaluate: {n_combinations}")
    pct_set = {0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100}

    initial_beta = param_grid.get('beta')[0]  # Default to 1 if not provided
    inital_noise_factor = param_grid.get('noise_factor')[0]  # Default to 0 if not provided

    for latent_dim, hidden_dims, dropout, lr, beta, noise_factor in combinations:
        if show_info:
            pct_complete = (combinations.index((latent_dim, hidden_dims, dropout, lr, beta, noise_factor)) + 1) / n_combinations * 100
            if int(pct_complete) in pct_set:
                print(f"Evaluating combination {combinations.index((latent_dim, hidden_dims, dropout, lr, beta, noise_factor)) + 1}/{n_combinations} ({pct_complete:.2f}% complete): "
                    f"latent_dim={latent_dim}, hidden_dims={hidden_dims}, dropout={dropout}, lr={lr}, beta={beta}, noise_factor={noise_factor}")
                pct_set.remove(int(pct_complete))

        # skip invalid combinations for AE, VGAE, BetaVAE
        if noise_factor != inital_noise_factor and model_type != 'DAE':
            continue
        # skip invalid combinations for AE, DAE, VAE
        if beta != initial_beta and model_type not in ['BetaVAE', 'BatchVAE']:
            continue

        # if final hidden layer is smaller than latent dim, skip
        if hidden_dims[-1] < latent_dim:
            continue

        # if first hidden layer is greater than input dim, skip
        if hidden_dims[0] > input_dim:
            continue

        post_training_model, mean_val_loss, std_val_loss = train_model(
            model_type=model_type,
            fold_loaders=fold_loaders,
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            latent_dim=latent_dim,
            dropout=dropout,
            lr=lr,
            beta=beta,
            noise_factor=noise_factor,
            n_batches=n_batches,  # Assuming n_batches is not needed for this function
            epochs=epochs,
            patience=patience,
            show_info=show_info
        )

        if mean_val_loss < best_val_loss:
            best_val_loss = mean_val_loss
            best_model_params = {
                'latent_dim': latent_dim,
                'hidden_dims': hidden_dims,
                'dropout': dropout,
                'lr': lr,
                'beta': beta,
                'noise_factor': noise_factor
            }
            best_model = post_training_model

    print(f"Best {model_type} model parameters: {best_model_params}")
    print(f"Best {model_type} model validation loss: {best_val_loss:.4f}")

    return best_model_params, best_val_loss