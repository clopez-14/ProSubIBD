"""
Hyperparameter tuning AE models and training pipeline for IBDome proteomics data.
"""

from ibd.config import set_seed
from ibd.ae_training import train_model
import numpy as np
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
    best_model_params = None
    best_score = float('inf') # mean val loss (+ leaky penalty for BatchVAE)
    best_score_dict = {}

    combinations = list(itertools.product(*param_grid.values()))

    n_combinations = len(combinations)
    print(f"Total hyperparameter combinations to evaluate: {n_combinations}")
    pct_set = {0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100}

    for latent_dim, hidden_dims, dropout, lr, beta, noise_factor, mmd_weight in combinations:
        if show_info:
            pct_complete = (combinations.index((latent_dim, hidden_dims, dropout, lr, beta, noise_factor, mmd_weight)) + 1) / n_combinations * 100
            if int(pct_complete) in pct_set:
                print(f"Evaluating combination {combinations.index((latent_dim, hidden_dims, dropout, lr, beta, noise_factor, mmd_weight)) + 1}/{n_combinations} ({pct_complete:.2f}% complete): "
                    f"latent_dim={latent_dim}, hidden_dims={hidden_dims}, dropout={dropout}, lr={lr}, beta={beta}, noise_factor={noise_factor}, mmd_weight={mmd_weight}")
                pct_set.remove(int(pct_complete))

        # if final hidden layer is smaller than latent dim, skip
        if hidden_dims[-1] < latent_dim:
            continue

        # if first hidden layer is greater than input dim, skip
        if hidden_dims[0] > input_dim:
            continue

        post_training_model, mean_val_loss, std_val_loss, batch_auc = train_model(
            model_type=model_type,
            fold_loaders=fold_loaders,
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            latent_dim=latent_dim,
            dropout=dropout,
            lr=lr,
            beta=beta,
            noise_factor=noise_factor,
            mmd_weight=mmd_weight,
            n_batches=n_batches,  # Assuming n_batches is not needed for this function
            epochs=epochs,
            patience=patience,
            show_info=show_info
        )

        leaky_penalty = None
        if batch_auc is not None and model_type in ['BatchVAE']:
            leaky_penalty = max(0.0, batch_auc - 0.5) * 2
            score = mean_val_loss + 0.5 * leaky_penalty
        else:
            score = mean_val_loss

        # 'score' instead of mean_val_loss to account for leaky penalty in BatchVAE
        if score < best_score:
            best_score = score
            best_model_params = {
                'latent_dim': latent_dim,
                'hidden_dims': hidden_dims,
                'dropout': dropout,
                'lr': lr,
                'beta': beta,
                'noise_factor': noise_factor,
                'mmd_weight': mmd_weight
            }
            best_score_dict = {
                'mean_val_loss': np.round(mean_val_loss, 4), # 4dp float
                'std_val_loss': np.round(std_val_loss, 4),
                'batch_auc': np.round(batch_auc, 4) if batch_auc is not None else None,
                'leaky_penalty': np.round(leaky_penalty, 4) if leaky_penalty is not None else None
            }

    print(f"Best {model_type} model parameters: {best_model_params}")
    print(f"Best {model_type} model score: {best_score:.4f}")
    print(f"Best {model_type} model score details:")
    for key, value in best_score_dict.items():
        print(f"  {key}: {value}")

    return best_model_params, best_score