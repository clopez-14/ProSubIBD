from ibd.training import (train_model, train_model_gnn)
from ibd.config import SAVED_MODELS_DIR, SEED, set_seed, DEVICE


# External imports
import numpy as np

import torch

from torch_geometric.data import Data
from torch_geometric.utils import negative_sampling, to_undirected

from sklearn.model_selection import KFold
from sklearn.metrics import silhouette_score, roc_auc_score, average_precision_score

from datetime import datetime
import itertools
import os

import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)


set_seed()

HIDDEN_DIM_CHOICES = {
    '32_16': [32, 16], 
    '16_8': [16, 8], 
    '32': [32], 
    '16': [16], 
    '8': [8]
    }

def get_cv_edge_splits(data: Data, n_folds: int = 5, show_info: bool = False) -> list:
    """
    Generate k disjoint edge splits for cross-validation given data containing x, edge_index for train and validation

    Parameters
    ----------
        data: PyG Data object containing x and edge_index for the full graph (train + val edges)
        device: torch.device object indicating the device to use ('cuda' or 'cpu')
        n_folds: number of folds for cross-validation
        random_state: random seed for reproducibility

    Returns
    -------
        list: list of (train_data, val_data) tuples for each fold
    """

    edge_index = data.edge_index

    print(f"Total edges in data.edge_index: {edge_index.shape[1]}") if show_info else None

    # work with undirected edges 
    mask = edge_index[0] < edge_index[1]
    if DEVICE == torch.device('cuda'):
        edges = edge_index[:, mask].T.cpu().numpy() # shape [num_edges, 2]
    else:
        edges = edge_index[:, mask].T.numpy() # shape [num_edges, 2]
    num_nodes = data.num_nodes

    # Shuffle edges
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    folds = []

    for train_idx, val_idx in kf.split(edges):
        train_edges = edges[train_idx]
        val_edges = edges[val_idx]

        # Convert to edge_index format (2, E) - adding both directions for undirected graph
        train_edge_index = to_undirected(torch.tensor(train_edges.T, dtype=torch.long))

        val_pos_edge_index = to_undirected(torch.tensor(val_edges.T, dtype=torch.long))

        # Sample negative edges for validation set - same no. as positive edges in val set
        # edges that do not exist in the original graph, used for evaluation of link prediction performance on validation set
        val_neg_edge_index = negative_sampling(
            edge_index=data.edge_index, 
            num_nodes=num_nodes, 
            num_neg_samples=val_pos_edge_index.shape[1],
            method='sparse' # default
        ).long()
        # val_neg_edge_index = to_undirected(torch.tensor(val_neg_edge_index, dtype=torch.long))

        folds.append({
            'train_edge_index': train_edge_index, 
            'val_pos_edge_index': val_pos_edge_index,
            'val_neg_edge_index': val_neg_edge_index})
        
    if show_info:
        for i, f in enumerate(folds):
            print(f"Fold number: {i+1}") 
            print(f"train_edge_index shape: {f['train_edge_index'].shape}, val_pos_edge_index shape: {f['val_pos_edge_index'].shape}, val_neg_edge_index shape: {f['val_neg_edge_index'].shape}")
            
    return folds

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


def make_objective_gnn(model_type, data, fold_splits, in_dim, epochs=100, patience=10, show_info=False):
    def objective(trial):
        latent_dim = trial.suggest_categorical('latent_dim', [4, 8])
        hidden_dims_key = trial.suggest_categorical('hidden_dims', list(HIDDEN_DIM_CHOICES.keys()))
        hidden_dims = HIDDEN_DIM_CHOICES[hidden_dims_key]
        heads = trial.suggest_categorical('heads', [1, 2, 4])
        dropout = trial.suggest_float('dropout', 0.0, 0.5)
        lr = trial.suggest_float('lr', 1e-4, 1e-2, log=True)


        beta = trial.suggest_float('beta', 1e-3, 10.0, log=True) if model_type in ['VGAE', 'ARVGA'] else -1
        discriminator_hidden_dim = trial.suggest_categorical('discriminator_hidden_dim', [16, 32, 64]) if model_type in ['ARVGA', 'ARGA'] else -1
        disc_lr = trial.suggest_float('disc_lr', 1e-4, 1e-2, log=True) if model_type in ['ARVGA', 'ARGA'] else -1
        n_disc_steps = trial.suggest_int('n_disc_steps', 1, 5) if model_type in ['ARVGA', 'ARGA'] else -1

        mean_val_loss, std_val_loss = train_model_gnn(
            model_type=model_type,
            x=data.x,
            fold_splits=fold_splits,
            in_dim=in_dim,
            hidden_dims=hidden_dims,
            latent_dim=latent_dim,
            heads=heads,
            dropout=dropout,
            lr=lr,
            beta=beta,
            discriminator_hidden_dim=discriminator_hidden_dim,
            disc_lr=disc_lr,
            n_disc_steps=n_disc_steps,
            epochs=epochs,
            patience=patience,
            show_info=show_info)

        trial.set_user_attr("mean_val_loss", mean_val_loss)
        trial.set_user_attr("std_val_loss", std_val_loss)

        return mean_val_loss

    return objective

def tune_hyperparameters_gnn(model_type, data, fold_splits, in_dim, n_trials=100, epochs=100, patience=10, show_info=False):
    objective = make_objective_gnn(model_type, data, fold_splits, in_dim, epochs=epochs, patience=patience, show_info=show_info)
    study = optuna.create_study(study_name=f"{model_type}_hyperparameter_tuning",
                                direction='minimize',
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True, catch=(ValueError, RuntimeError))

    best_params = dict(study.best_trial.params)
    best_params['hidden_dims'] = HIDDEN_DIM_CHOICES[best_params['hidden_dims']]

    for k, default in [('beta', -1), ('discriminator_hidden_dim', -1), ('disc_lr', -1), ('n_disc_steps', -1)]:
        best_params.setdefault(k, default)

    print(f"Best hyperparameters for {model_type}: {best_params}")
    print(f"Best mean validation loss: {study.best_trial.value:.4f} ± {study.best_trial.user_attrs['std_val_loss']:.4f}")

    return best_params, study.best_trial.value

