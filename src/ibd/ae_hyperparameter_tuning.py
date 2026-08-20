"""
Hyperparameter tuning AE models and training pipeline for IBDome proteomics data.
"""

from ibd.config import set_seed, SEED
from ibd.ae_training import train_model
import numpy as np
import itertools

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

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

HIDDEN_DIM_CHOICES = {
    '32_16': [32, 16], 
    '16_8': [16, 8], 
    '32': [32], 
    '16': [16], 
    '8': [8]
    }

def make_objective(model_type, fold_loaders, n_batches, input_dim, epochs=100, patience=10, show_info=False):
    def objective(trial):
        # define hyperparameter search space
        latent_dim = trial.suggest_categorical('latent_dim', [4, 8])

        hidden_dims_key = trial.suggest_categorical('hidden_dims', list(HIDDEN_DIM_CHOICES.keys()))
        hidden_dims = HIDDEN_DIM_CHOICES[hidden_dims_key]

        dropout = trial.suggest_float('dropout', 0.0, 0.5)
        lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)

        # conditional hyperparameters based on model type
        if model_type in ['BetaVAE', 'BatchVAE']:
            beta = trial.suggest_float('beta', 1e-5, 100, log=True)
        else:
            beta = -1  # not used

        if model_type == 'DAE':
            noise_factor = trial.suggest_float('noise_factor', 0.05, 0.5)
        else:
            noise_factor = -1  # not used

        if model_type == 'BatchVAE':
            mmd_weight = trial.suggest_float('mmd_weight', 1e-3, 100, log=True)
        else:
            mmd_weight = -1  # not used


        if hidden_dims[-1] < latent_dim or hidden_dims[0] > input_dim:
            raise optuna.TrialPruned()  # Skip invalid configurations

        _, mean_val_loss, std_val_loss, batch_auc = train_model(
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

        trial.set_user_attr("mean_val_loss", np.round(mean_val_loss, 4))
        trial.set_user_attr("std_val_loss", np.round(std_val_loss, 4))
        trial.set_user_attr("batch_auc", np.round(batch_auc, 4) if batch_auc is not None else None)
        trial.set_user_attr("leaky_penalty", np.round(leaky_penalty, 4) if leaky_penalty is not None else None)

        return score

    return objective

def optuna_tuning(
        model_type: str,
        fold_loaders: list,
        n_batches: int,
        input_dim: int,
        n_trials: int = 100,
        epochs: int = 100,
        patience: int = 10,
        show_info: bool = False
): 
    objective = make_objective(model_type, fold_loaders, n_batches, input_dim, epochs, patience, show_info)
    study = optuna.create_study(study_name=f"{model_type}_hyperparameter_tuning",
                                direction='minimize',
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best_trial = study.best_trial
    best_params = best_trial.params

    best_params['hidden_dims'] = HIDDEN_DIM_CHOICES[best_params['hidden_dims']]  # Convert back to list

    for missing in ['beta', 'noise_factor', 'mmd_weight']:
        best_params.setdefault(missing, -1)  # Set to -1 if not present


    print(f"Best {model_type} model parameters: {best_params}")
    print(f"Best {model_type} model score: {best_trial.value:.4f}")
    print(f"Best {model_type} model score details:")
    for key in ['mean_val_loss', 'std_val_loss', 'batch_auc', 'leaky_penalty']:
        value = best_trial.user_attrs.get(key, None)
        print(f"  {key}: {round(value, 4) if isinstance(value, float) else value}")

    return best_params, best_trial.value