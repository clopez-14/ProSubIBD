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


"""

DEPRACTED / Now using optuna for hyperparameter tuning instead of grid search

"""

from ibd.training import train_vgae, test_vgae
from ibd.models import ProtVGAE, AttEncoder, DAEGC, ARVGA, ARGA, GATEncoder, GCNEncoder
from ibd.config import SAVED_MODELS_DIR, SEED, set_seed, DEVICE
from ibd.daegc_phases import initialize_centroids, finetune, get_clusters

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

# hyperparameter tuning for (V)GAE
def run_fold(data: Data, fold_split: dict,
            model: torch.nn.Module, beta: float, optimizer: torch.optim.Optimizer,
            epochs: int,
            patience: int = 20,
            show_info: bool = False) -> dict:
    
    """
    Train and evaluate one fold given fold split

    Parameters
    ----------
        data: PyG Data object containing x and edge_index for the full graph (train + val edges), used only for features x
        fold_split: dictionary containing train_edge_index, val_pos_edge_index, val_neg_edge_index for this fold
        model: untrained GAE/VGAE model to train on this fold
        optimizer: optimizer for training the model
        epochs: maximum number of epochs to train
        metric: metric to use for tracking best epoch ('auc' or 'ap')
        patience: number of epochs with no improvement on metric before early stopping
        show_info: whether to print training information during training


    Returns
    -------
    dict: metrics for this fold
    """
    train_edge_index = fold_split['train_edge_index']
    val_pos_edge_index = fold_split['val_pos_edge_index']
    val_neg_edge_index = fold_split['val_neg_edge_index']

    x = data.x

    best_composite_score = -np.inf
    best_val_auc = -np.inf
    best_val_ap = -np.inf
    best_epoch = -1
    patience_counter = 0

    # aurocs, aps = [], [] # for full tracking of metrics

    best_attn_weights, best_attn_weights_val = None, None # for tracking attention weights if using ProtVGAE

    for epoch in range(epochs):
        print(f"Epoch {epoch+1}/{epochs}") if show_info else None
        if isinstance(model, ProtVGAE):
            loss, kl_loss, attn_weights = train_vgae(model=model, beta=beta, optimizer=optimizer, train_data=Data(x=x, edge_index=train_edge_index))
        else:
            loss, kl_loss = train_vgae(model=model, beta=beta, optimizer=optimizer, train_data=Data(x=x, edge_index=train_edge_index))
            attn_weights = torch.tensor(0.0) # dummy value for non-ProtVGAE models to avoid errors when trying to save later
        print(f"Total Train Loss: {loss:.4f} | KL Loss: {kl_loss:.4f}") if show_info else None

        # Validation
        test_data = Data(x=x, edge_index=train_edge_index) # use train edges for encoding during validation, but evaluate on val edges
        test_data.pos_edge_label_index = val_pos_edge_index
        test_data.neg_edge_label_index = val_neg_edge_index


        if isinstance(model, ProtVGAE):
            val_auc, val_ap, z_val, attn_weights_val = test_vgae(model, test_data=test_data)
        else:
            val_auc, val_ap, z_val = test_vgae(model, test_data=test_data)
            attn_weights_val = torch.tensor(0.0) # dummy value for non-ProtVGAE models to avoid errors when trying to save later

        print(f"Validation AUC: {val_auc:.4f} | Validation AP: {val_ap:.4f}") if show_info else None
        
        composite_score = 0.25 * val_auc + 0.75 * val_ap  # weighted composite score to track best epoch, prioritizing AP over AUC
        if composite_score > best_composite_score:
            best_composite_score = composite_score
            best_val_auc = val_auc
            best_val_ap = val_ap
            best_epoch = epoch
            patience_counter = 0  # reset patience counter when we get a new best

            best_attn_weights = attn_weights 
            best_attn_weights_val = attn_weights_val
        else:
            patience_counter += 1

        # Early stopping check
        if patience_counter >= patience:
            if show_info:
                print(f"Early stopping at epoch {epoch+1} due to no improvement in composite score for {patience} consecutive epochs.")
                print(f"Best epoch: {best_epoch+1} with composite score: {best_composite_score:.4f}")
            break

        # aurocs.append(val_auc)
        # aps.append(val_ap)
    
    # aurocs = np.array(aurocs)
    # aps = np.array(aps)


    if isinstance(model, ProtVGAE):
        return {
            'best_auc': best_val_auc,
            'best_ap': best_val_ap,
            'best_epoch': best_epoch,
        } , z_val, best_attn_weights, best_attn_weights_val
    else:

        return {
            'best_auc': best_val_auc,
            'best_ap': best_val_ap,
            'best_epoch': best_epoch,
        } , z_val




def vgae_tuning(data: Data,
                param_grid: dict,
                fold_splits: list,
                show_info: bool = False,
                save_models: bool = True,
                dir: str = SAVED_MODELS_DIR
                ) -> tuple:
    """
    Perform hyperparameter tuning for (V)GAE using k-fold cross-validation on edges and return best model and params

    Parameters
    ----------
        data: PyG Data object containing x and edge_index for the full graph (train + val edges)
        param_grid: dictionary of hyperparameters to search over
        fold_splits: list of dictionaries containing train_edge_index, val_pos_edge_index, val_neg_edge_index for each fold
        device: torch.device object indicating the device to use ('cuda' or 'cpu')
        show_info: whether to print training information during training
        save_models: whether to save the best model and its info to disk
        dir: directory to save the best model and its info

    Returns:
    - best_model: trained model with best performance on eval_metric across all folds and hyperparameter combinations
    - best_params: hyperparameters corresponding to best_model
    - best_z: latent representations from best_model
    - score_dict: dictionary containing mean and std of AUC and AP across folds for best_model
    - new_dir_path: directory where best model and info are saved
    """

    # Record time taken for tuning
    start_time = datetime.now()

    # check keys in param_grid
    expected_keys = ['hidden_dims', 'latent_dim', 'heads', 'lr', 'dropout', 'variational', 'beta']

    for key in expected_keys:
        if key not in param_grid:
            raise ValueError(f"Missing key '{key}' in param_grid. Expected keys: {expected_keys}")
        
    # check for extra keys in param_grid
    for key in param_grid.keys():
        if key not in expected_keys:
            raise ValueError(f"Unexpected key '{key}' in param_grid. Expected keys: {expected_keys}")



    print(f"Fold sizes: "
          f"train edges: {[f['train_edge_index'].shape[1] for f in fold_splits]} | "
          f"pos val edges: {[f['val_pos_edge_index'].shape[1] for f in fold_splits]} |"
          f"neg val edges: {[f['val_neg_edge_index'].shape[1] for f in fold_splits]}\n") if show_info else None

    best_model = None
    best_params = None
    best_composite_score = -np.inf #
    # scores from best model
    score_dict = {
        'mean_auc': None,
        'std_auc': None,
        'mean_ap': None,
        'std_ap': None
    }

    combinations = list(itertools.product(*param_grid.values()))
    num_combinations = len(combinations)

    print(f"Total hyperparameter combinations to evaluate: {num_combinations}")

    pct = {0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100}  # checkpoints for progress updates

    for index, c in enumerate(combinations):
        # print progress 
        percent_completion = (index + 1) / num_combinations * 100
        if percent_completion >= min(pct):
            print(f"{min(pct):.2f}% completed...")
            pct.remove(min(pct))
    
        params = dict(zip(param_grid.keys(), c))
        print(f"Evaluating combination: {params}") if show_info else None

        # logic to skip unwanted combinations
        # ensure input > first hidden layer > latent dim
        if params['hidden_dims'][-1]*params['heads'] <= params['latent_dim']:
            continue
        
        if params['hidden_dims'][-1] <= params['latent_dim']:
            continue

        if params['hidden_dims'][0] > data.num_features:
            continue

        if params['variational'] == False and params['beta'] != param_grid['beta'][0]: 
            print(f"Skipping combination with beta {params['beta']} since beta is only relevant for variational models.") if show_info else None
            continue

        model_fold_results = {}

        for i, fold in enumerate(fold_splits):
            print(f"Starting fold {i+1}/{len(fold_splits)} for current combination") if show_info else None

            # initialize new model and optimizer for each fold to ensure fair evaluation
            encoder = AttEncoder(in_dim=data.num_features, hidden_dims=params['hidden_dims'], 
                                 latent_dim=params['latent_dim'], heads=params['heads'], 
                                 dropout=params['dropout'],
                                 variational=params['variational'])
            model = ProtVGAE(encoder=encoder, decoder=None, variational=params['variational'])
            model = model.to(DEVICE)
            
            optimizer = torch.optim.Adam(model.parameters(), lr=params['lr']) 

            fold_metrics, z, attn_weights, attn_weights_val = run_fold(data=data,
                                       fold_split=fold, 
                                       model=model, 
                                       beta=params['beta'],
                                       optimizer=optimizer, 
                                       epochs=150, 
                                       patience=20, 
                                       show_info=show_info
            )
            
            print(f"{fold_metrics}\n") if show_info else None

            model_fold_results[i] = fold_metrics

        # average metric across folds for this combination
        mean_auc = np.mean([m['best_auc'] for m in model_fold_results.values()])
        std_auc = np.std([m['best_auc'] for m in model_fold_results.values()])
        mean_ap = np.mean([m['best_ap'] for m in model_fold_results.values()])
        std_ap = np.std([m['best_ap'] for m in model_fold_results.values()])

        print(f"Combination {params}\nMean AUC: {mean_auc:.4f} ± {std_auc:.4f} | Mean AP: {mean_ap:.4f} ± {std_ap:.4f}\n") if show_info else None
        
        composite_score = 0.25 * mean_auc + 0.75 * mean_ap  # weighted composite score to track best epoch, prioritizing AP over AUC


        if composite_score > best_composite_score:
            best_composite_score = composite_score
            best_params = params
            score_dict = {
                'mean_auc': mean_auc,
                'std_auc': std_auc,
                'mean_ap': mean_ap,
                'std_ap': std_ap
            }
            # save model (from last fold)
            best_model = model
            best_z = z
            best_attn_weights = attn_weights
            best_attn_weights_val = attn_weights_val

    print(f"Completed, saving results...")


    # save to new directory with timestamp
    time_taken = datetime.now() - start_time
    # print(mins, secs) for readability
    mins, secs = divmod(time_taken.total_seconds(), 60)
    print(f"Time taken for hyperparameter tuning: {int(mins)} minutes and {int(secs)} seconds")

    print(f"Saving to directory: {dir}")
    with open(dir + "/INFO.txt", "a") as f:
        f.write("------- ProtVGAE -------\n")
        f.write(f"Time taken for hyperparameter tuning: {int(mins)} mins {int(secs)} secs\n")
        f.write("\n\nBEST PARAMS:\n")
        for key, value in best_params.items():
            f.write(f"{key}: {value}\n")
        

        f.write(f"BEST CV Scores\n")
        f.write(f"AUC: {score_dict['mean_auc']:.4f} +/- {score_dict['std_auc']:.4f}\n")
        f.write(f"AP: {score_dict['mean_ap']:.4f} +/- {score_dict['std_ap']:.4f}\n")
        
        f.write("\n\n")
    if save_models:
        save_run(best_model, best_z, best_attn_weights, best_attn_weights_val, dir)

    return best_model, best_params, best_z, score_dict, dir

def save_run(model, z, attn_weights, attn_weights_val, dir) -> None:
    """
    Save model, latent space, and attention weights to specified directory

    Parameters
    ----------
        model: trained (V)GAE model
        z: latent representations from model
        attn_weights: attention weights from model
        attn_weights_val: attention weights for validation edges
        dir: directory to save model and info
    
    Returns
    -------
        None
    """

    print(f"Saving model, latent space, and attention weights to directory: {dir}")

    if not os.path.exists(dir):
        os.makedirs(dir)

    model_path = dir + "/model_state_dict.pth"
    z_path = dir + "/model_latent_space.npy"
    attn_weights_path = dir + "/model_attn_weights.pt"
    val_attn_weights_path = dir + "/model_attn_weights_val.pt"
    
    torch.save(model.state_dict(), model_path)
    np.save(z_path, z.cpu().detach().numpy())
    torch.save(attn_weights, attn_weights_path)
    torch.save(attn_weights_val, val_attn_weights_path)



def train_arvga(model: torch.nn.Module, 
                data: Data,
                fold_split: dict,
                epochs: int,
                lr_encoder: float,
                lr_discriminator: float,
                show_info: bool = False
                ) -> tuple:
    """
    Train ARGA/ARVGA model

    For each epoch:
        Step 1: Discriminator update 
        Step 2: Encoder/Decoder update via reconstruction loss
        Step 3: Encoder update via adversarial loss

    Parameters
    ----------
        model: ARGA/ARVGA model
        data: PyG Data object containing x, edge_index, and edge_index_M
        epochs: number of training epochs
        lr_encoder: learning rate for encoder/decoder
        lr_discriminator: learning rate for discriminator
        val_ratio: ratio of validation set for early stopping

    Returns
    -------
        model: train model (best val auc/ap checkpoint loaded)
        history: dict containing training and validation losses and metrics
    """
    train_edge_index = fold_split['train_edge_index']
    val_pos_edge_index = fold_split['val_pos_edge_index']
    val_neg_edge_index = fold_split['val_neg_edge_index']

    model = model.to(DEVICE)
    data = data.to(DEVICE)

    train_edge_index = train_edge_index.to(DEVICE)
    val_pos_edge_index = val_pos_edge_index.to(DEVICE)
    val_neg_edge_index = val_neg_edge_index.to(DEVICE)

    x = data.x
    num_nodes = data.num_nodes

    # Set up optimizers for encoder/decoder and discriminator
    optimizer_encoder = torch.optim.Adam(
        itertools.chain(model.encoder.parameters(), model.decoder.parameters()),
        lr=lr_encoder
    )

    optimizer_discriminator = torch.optim.Adam(
        model.discriminator.parameters(),
        lr=lr_discriminator
    )

    history = {
        'recon_loss': [],
        'discriminator_loss': [],
        'generator_loss': [],
        'val_auc': [],
        'val_ap': []
    }


    best_composite_score = -np.inf
    best_epoch = -1
    patience_counter = 0
    best_val_auc = 0.0
    best_val_ap = 0.0

    best_model_state_dict = None

    for epoch in range(epochs):
        model.train()

        # Step 1: Discriminator update
        z = model.encode(x, train_edge_index)

        optimizer_discriminator.zero_grad()
        d_loss = model.discriminator_loss(z)

        d_loss.backward()
        optimizer_discriminator.step()

        # Step 2: Encoder/Decoder update via reconstruction loss
        optimizer_encoder.zero_grad()
        z = model.encode(x, train_edge_index)
        recon_loss = model.recon_loss(z, train_edge_index, num_nodes)
        recon_loss.backward()
        optimizer_encoder.step()

        # Step 3: Encoder update via adversarial loss
        optimizer_encoder.zero_grad()
        z = model.encode(x, train_edge_index)
        g_loss = model.generator_loss(z)
        g_loss.backward()
        optimizer_encoder.step()

        # Validation
        model.eval()
        with torch.no_grad():
            z_val = model.encode(x, train_edge_index)
            pos_logits = model.decoder(z_val, val_pos_edge_index)
            neg_logits = model.decoder(z_val, val_neg_edge_index)

            logits = torch.cat([pos_logits, neg_logits], dim=0).sigmoid().cpu().numpy()
            labels = np.concatenate([np.ones(pos_logits.size(0)), 
                                np.zeros(neg_logits.size(0))])

            # if contains NaN values, skip this epoch
            if np.isnan(logits).any():
                print(f"Epoch {epoch+1}: NaN values in logits, skipping validation metrics calculation.") if show_info else None
                val_auc = 0.0
                val_ap = 0.0
            else:
                val_auc = roc_auc_score(labels, logits)
                val_ap = average_precision_score(labels, logits)

        print(f"Validation AUC: {val_auc:.4f} | Validation AP: {val_ap:.4f}") if show_info else None

        if show_info and ((epoch + 1) % 10 == 0 or epoch == 0):
            print(f"Epoch [{epoch + 1}/{epochs}]")
            print(f"Recon Loss: {recon_loss.item():.4f} | D Loss: {d_loss.item():.4f} | G Loss: {g_loss.item():.4f}\n")
            print(f"Val AUC: {val_auc:.4f} | Val AP: {val_ap:.4f}")

        
        history['recon_loss'].append(recon_loss.item())
        history['discriminator_loss'].append(d_loss.item())
        history['generator_loss'].append(g_loss.item())
        history['val_auc'].append(val_auc)
        history['val_ap'].append(val_ap)

        composite_score = 0.25 * val_auc + 0.75 * val_ap
        if composite_score > best_composite_score:
            best_composite_score = composite_score
            best_epoch = epoch
            patience_counter = 0

            # Save the best model state dict
            best_model_state_dict = model.state_dict()
        else:
            patience_counter += 1

        if patience_counter >= 20:
            print(f"Early stopping at epoch {epoch + 1}. Best epoch: {best_epoch + 1} with Val AUC: {best_val_auc:.4f} and Val AP: {best_val_ap:.4f}") if show_info else None
            break
        

    # Load the best model state dict before returning
    if best_model_state_dict is not None:
        model.load_state_dict(best_model_state_dict)
        print(f"Best model loaded with Val AUC: {best_val_auc:.4f} and Val AP: {best_val_ap:.4f}") if show_info else None

    else:
        print("No improvement in validation AUC/AP during training.")


    return model, history

def arvga_tuning(
        data: Data,
        param_grid: dict,
        fold_splits: list,
        dir: str,
        show_info: bool = True
) -> tuple:
    """
    Hyperparameter tuning for ARGA/ARVGA model using k-fold cross-validation on edges
    
    Parameters
    ----------
        data: PyG Data object containing x and edge_index (train + val edges)
        param_grid: dictionary of hyperparameters to search over
        fold_splits: list of dictionaries containing train_edge_index, val_pos_edge_index, val_neg_edge_index for each fold
        dir: directory to save the best model and its info
        device: torch.device object indicating the device to use ('cuda' or 'cpu')
        show_info: whether to print training information during training
    
    Returns
    -------
        best_model: trained ARGA/ARVGA model with best performance on composite score across all folds and hyperparameter combinations
        best_params: hyperparameters corresponding to best_model
        dir: directory where best model and info are saved
    """
    
    keys = list(param_grid.keys())
    combinations = list(itertools.product(*param_grid.values()))
    num_combinations = len(combinations)

    start_time = datetime.now()
    print(f"Starting ARVGA hyperparameter tuning at {start_time.strftime('%Y-%m-%d %H:%M:%S')}")

    print(f"Total hyperparameter combinations to evaluate: {num_combinations}")

    best_model = None
    best_params = None
    best_composite_score = -np.inf
    best_metrics = None


    pct_complete = {0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100}
    for idx, combination in enumerate(combinations):
        params = dict(zip(keys, combination))

        percentage_complete = (idx + 1) / num_combinations * 100
        if percentage_complete >= min(pct_complete):
            print(f"{percentage_complete:.0f}% complete")
            pct_complete.remove(min(pct_complete))


        model_results = [] # results for each fold

        for fold_num, fold_split in enumerate(fold_splits):
            if params['variational']:
                model = ARVGA(
                    in_dim=data.num_features,
                    hidden_dims=params['hidden_dims'],
                    latent_dim=params['latent_dim'],
                    variational=True,
                    heads= params['heads'],
                    discriminator_hidden_dim=params['discriminator_hidden_dim'],
                    dropout=params['dropout']
                )
            else:
                model = ARGA(
                    in_dim=data.num_features,
                    hidden_dims=params['hidden_dims'],
                    latent_dim=params['latent_dim'],
                    variational=False,
                    heads=params['heads'],
                    discriminator_hidden_dim=params['discriminator_hidden_dim'],
                    dropout=params['dropout']
                )

            # Train the model on the current fold
            model, history = train_arvga(
                model=model,
                data=data,
                fold_split=fold_split,
                epochs=150,
                lr_encoder=params['lr_encoder'],
                lr_discriminator=params['lr_discriminator'],
                show_info=show_info
            )

            fold_auc = max(history['val_auc'])
            fold_ap = max(history['val_ap'])
            model_results.append({
                'best_auc': fold_auc,
                'best_ap': fold_ap
            })
        
        mean_auc = np.mean([result['best_auc'] for result in model_results])
        mean_ap = np.mean([result['best_ap'] for result in model_results])

        composite_score = 0.25 * mean_auc + 0.75 * mean_ap

        if composite_score > best_composite_score:
            best_model = model
            best_composite_score = composite_score
            best_metrics = {
                'mean_auc': mean_auc,
                'std_auc': np.std([result['best_auc'] for result in model_results]),
                'mean_ap': mean_ap,
                'std_ap': np.std([result['best_ap'] for result in model_results])
            }
            best_params = params
    
    tuning_time = datetime.now() - start_time
    mins, secs = divmod(tuning_time.total_seconds(), 60)
    tuning_time = f"{int(mins)} minutes and {int(secs)} seconds"
    print(f"Time taken: {tuning_time}")
    # print best hyperparameters and metrics
    print(f"Best hyperparameters: {best_params}")
    print(f"AUC: {best_metrics['mean_auc']:.4f} ± {best_metrics['std_auc']:.4f} | AP: {best_metrics['mean_ap']:.4f} ± {best_metrics['std_ap']:.4f}\n")


    with open(dir + "INFO.txt", "a") as f:
        f.write("\n--------- ARVGA ---------")
        f.write(f"\n\nTime taken for hyperparameter tuning: {tuning_time}\n")
        f.write(f"\n\nBest hyperparameters:\n")
        for key, value in best_params.items():
            f.write(f"{key}: {value}\n")

        f.write("\n\nBest CV Scores:\n")
        f.write(f"AUC: {best_metrics['mean_auc']:.4f} ± {best_metrics['std_auc']:.4f}\n")
        f.write(f"AP: {best_metrics['mean_ap']:.4f} ± {best_metrics['std_ap']:.4f}\n")


    torch.save(best_model.state_dict(), dir + "arvga_model.pt")
    print(f"Best model and results saved to: {dir}")

    return best_model, best_params, dir


def run_pretrain_fold(model: DAEGC, 
                       data: Data,
                       fold_split: list,
                       optimizer: torch.optim.Optimizer,
                       pretrain_epochs: int,
                       patience: int,
                       show_info: bool):
    """
    Tune DAEGC model's GAT layer hyperparameters using pretraining with validation

    Parameters
    ----------
        model: untrained DAEGC model to train on this fold
        data: PyG Data object containing x and edge_index for the full graph (train + val edges), used only for features x
        fold_split: dictionary containing train_edge_index, val_pos_edge_index, val_neg_edge_index for this fold
        optimizer: optimizer for training the model
        pretrain_epochs: maximum number of epochs to pretrain the model
        patience: number of epochs with no improvement on composite score before early stopping
        show_info: whether to print training information during training
        device: PyTorch device to use for training

    Returns
    -------
        dict: metrics for this fold (best AUC, best AP, best epoch)
    """

    # Use only features, num_nodes and edge_index_M from full data for pretraining and validation
    x = data.x.to(DEVICE)
    num_nodes = data.num_nodes
    edge_index_M = data.edge_index_M.to(DEVICE)

    # get train and validation edges from folds
    train_edge_index = fold_split['train_edge_index'].to(DEVICE)
    val_pos_edge_index = fold_split['val_pos_edge_index'].to(DEVICE)
    val_neg_edge_index = fold_split['val_neg_edge_index'].to(DEVICE)

    train_data = Data(x=x, edge_index=train_edge_index, num_nodes=num_nodes)

    best_composite_score = -np.inf
    best_val_auc = 0
    best_val_ap = 0
    patience_counter = 0
    best_epoch = -1

    for epoch in range(pretrain_epochs):
        model.train()
        optimizer.zero_grad()

        z = model.encode(x, train_data.edge_index, edge_index_M)

        recon_loss = model.recon_loss(z, train_edge_index, num_nodes)
        loss = recon_loss
        loss.backward()
        optimizer.step()

        # validation
        test_data = Data(x=x, edge_index=val_pos_edge_index, num_nodes=num_nodes)
        model.eval()
        with torch.no_grad():
            z_val = model.encode(x, test_data.edge_index, edge_index_M)

            pos_logits = model.decoder(z_val, val_pos_edge_index)
            neg_logits = model.decoder(z_val, val_neg_edge_index)

            logits = torch.cat([pos_logits, neg_logits], dim=0).sigmoid().cpu().numpy()

            labels = np.concatenate([np.ones(pos_logits.size(0)), np.zeros(neg_logits.size(0))], axis=0)

            val_auc = roc_auc_score(labels, logits)
            val_ap = average_precision_score(labels, logits)

            composite_score = 0.25 * val_auc + 0.75 * val_ap

            if composite_score > best_composite_score:
                best_composite_score = composite_score
                best_val_auc = val_auc
                best_val_ap = val_ap
                best_epoch = epoch
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch} due to no improvement in composite score for {patience} epochs.") if show_info else None
                break

    return {
        "best_auc": best_val_auc,
        "best_ap": best_val_ap,
        "best_epoch": best_epoch}

def daegc_tuning(
        data: Data,
        param_grid: dict,
        fold_splits: list,
        show_info: bool = False,
        dir: str = SAVED_MODELS_DIR
):
    """
    Hyperparameter tuning for DAEGC model's GAT layer using k-fold cross-validation on edges 

    Parameters
    ----------
        data: PyG Data object containing x and edge_index (train + val edges)
        param_grid: dictionary of hyperparameters to search over
        fold_splits: list of dictionaries containing train_edge_index, val_pos_edge_index, val_neg_edge_index for each fold
        device: torch.device object indicating the device to use ('cuda' or 'cpu')
        show_info: whether to print training information during training
        dir: directory to save the best model and its info

    Returns
    -------
        best_model: trained DAEGC model with best performance on composite score across all folds and hyperparameter combinations
        best_params: hyperparameters corresponding to best_model
        score_dict: dictionary containing mean and std of AUC and AP across folds for best_model
        new_dir_path: directory where best model and info are saved
    """

    # Record time taken for tuning
    start_time = datetime.now()

    # check keys in param_grid
    expected_keys = ['hidden_dim', 'latent_dim', 'heads', 'dropout', 'pretrain_lr',
                     'finetune_lr', 'beta', 'n_clusters']
    for key in expected_keys:
        if key not in param_grid:
            raise ValueError(f"Missing key '{key}' in param_grid. Expected keys: {expected_keys}")
        
    # check for extra keys in param_grid
    for key in param_grid.keys():
        if key not in expected_keys:
            raise ValueError(f"Unexpected key '{key}' in param_grid. Expected keys: {expected_keys}")


    print(f"Fold sizes: "
          f"train edges: {[f['train_edge_index'].shape[1] for f in fold_splits]} | "
          f"pos val edges: {[f['val_pos_edge_index'].shape[1] for f in fold_splits]} |"
          f"neg val edges: {[f['val_neg_edge_index'].shape[1] for f in fold_splits]}\n") if show_info else None
    
    best_model = None
    best_params = None
    best_composite_score = -np.inf
    score_dict = {
        'mean_auc': None,
        'std_auc': None,
        'mean_ap': None,
        'std_ap': None
    }

    combinations = list(itertools.product(*param_grid.values()))
    num_combinations = len(combinations)

    print(f"Total hyperparameter combinations to evaluate: {num_combinations}")

    pct = {0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100} # checkpoints for progress updates

    for index, c in enumerate(combinations):

        # print progress
        percent_completion = (index + 1) / num_combinations * 100
        if percent_completion >= min(pct):
            print(f"{min(pct):.2f}% completed...")
            pct.remove(min(pct))

        params = dict(zip(param_grid.keys(), c))

        print(f"Evaluating combination: {params}") if show_info else None

        # remove redundant combinations
        if params['latent_dim'] > params['hidden_dim']:
            print(f"Skipping combination {params} because latent_dim > hidden_dim") if show_info else None
            continue

        if params['hidden_dim'] * params['heads'] > data.num_features:
            print(f"Skipping combination {params} because hidden_dim * heads > in_dim") if show_info else None
            continue

        model_fold_results = {}


        for i, fold in enumerate(fold_splits):
            print(f"Starting fold {i+1}/{len(fold_splits)} for current combination") if show_info else None

            # initialize new model and optimizer for each fold to ensure fair evaluation
            model = DAEGC(
                in_dim=data.num_features,
                hidden_dim=params['hidden_dim'],
                latent_dim=params['latent_dim'],
                n_clusters=params['n_clusters'],
                heads=params['heads'],
                dropout=params['dropout']
            ).to(DEVICE)

            optimizer = torch.optim.Adam(model.parameters(), lr=params['pretrain_lr'])

            fold_metrics = run_pretrain_fold(
                model=model,
                data=data,
                fold_split=fold,
                optimizer=optimizer,
                pretrain_epochs=150,
                patience=20,
                show_info=False
            )

            print(f"{fold_metrics}\n") if show_info else None

            model_fold_results[i] = fold_metrics

        mean_auc = np.mean([m['best_auc'] for m in model_fold_results.values()])
        std_auc = np.std([m['best_auc'] for m in model_fold_results.values()])
        mean_ap = np.mean([m['best_ap'] for m in model_fold_results.values()])
        std_ap = np.std([m['best_ap'] for m in model_fold_results.values()])

        print(f"Combination {params}\nMean AUC: {mean_auc:.4f} ± {std_auc:.4f} | Mean AP: {mean_ap:.4f} ± {std_ap:.4f}\n") if show_info else None


        # Take model and run phases 2-4 to get final training silhouette score 
        initial_labels = initialize_centroids(model=model, 
                                                data=data,
                                                n_clusters=params['n_clusters'])
        
        finetune_history = finetune(
            model=model,
            data=data,
            initial_labels=initial_labels,
            epochs=150,
            lr=params['finetune_lr'],
            beta=params['beta'],
            update_interval = 5,
            convergence_delta= 0.001,
            patience=20
        )

        labels, z_np, q_np = get_clusters(model=model, data=data)

        if len(np.unique(labels)) < 2:
            print(f"Skipping combination {params} because only one cluster found")
            continue

        sc = silhouette_score(z_np, labels)
        normalised_sc = (sc + 1) / 2 # normalise silhouette score to [0,1] for composite score calculation


        composite_score = 0.2 * mean_auc + 0.4 * mean_ap + 0.4 * normalised_sc # since ap is in [0,1] and normalised silhouette score is in [0,1], this composite score is in [0,1]

        if composite_score > best_composite_score:
            best_composite_score = composite_score
            best_params = params
            score_dict = {
                'mean_auc': mean_auc,
                'std_auc': std_auc,
                'mean_ap': mean_ap,
                'std_ap': std_ap
            }
            best_model = model

    print(f"Completed tuning DAEGC GAT...")

    # save to new directory with timestamp
    time_taken = datetime.now() - start_time
    mins, secs = divmod(time_taken.total_seconds(), 60)
    print(f"Time taken for hyperparameter tuning: {int(mins)} minutes and {int(secs)} seconds")

    print(f"Saving to directory: {dir}")
    with open(dir + "/INFO.txt", "a") as f:
        f.write("\n------- DAEGC -------")
        f.write(f"\n\nTime taken for hyperparameter tuning: {int(mins)} mins {int(secs)} secs\n")
        f.write("\n\nBEST Hyperparameters:\n")
        for key, value in best_params.items():
            f.write(f"{key}: {value}\n")

        f.write(f"BEST CV Scores\n")
        f.write(f"AUC: {score_dict['mean_auc']:.4f} +/- {score_dict['std_auc']:.4f}\n")
        f.write(f"AP: {score_dict['mean_ap']:.4f} +/- {score_dict['std_ap']:.4f}\n")

        f.write("\n\n")

    return best_model, best_params, score_dict, dir