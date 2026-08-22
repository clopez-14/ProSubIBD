from ibd.daegc_phases import run_daegc_pipeline
from ibd.models import DAEGC
from ibd.utils import intrinsic_metrics
from ibd.config import set_seed, DEVICE

from ibd.hyperparameter_tuning import vgae_tuning, daegc_tuning, arvga_tuning
from ibd.training import test_vgae, train_vgae
# External imports
import numpy as np
import pandas as pd
import torch
from torch_geometric.transforms import RandomLinkSplit
from torch_geometric.data import Data

from sklearn.metrics import roc_auc_score, average_precision_score



from datetime import datetime
import os
import itertools

set_seed()


def run_vgae(train_data: Data,
             train_fold_splits: list,
             test_data: Data,
        param_grid: dict,
        results_dir: str):
    """
    Run VGAE model on the specified dataset and disease subset.

    Parameters
    ----------
        dataset : str
            Name of the dataset to use (default is "ukbb").
        disease : str
            Disease subset to extract from the dataset (default is "CD").
        k : int
            Number of nearest neighbors for graph construction (default is 5).
        knn_metric : str
            Metric to use for k-NN graph construction (default is 'pearson').
        normalise : bool
            Whether to normalise the feature matrix before graph construction (default is False).

    Returns
    -------
        best_model: trained VGAE model with best performance on eval_metric across all folds and hyperparameter combinations
        best_params: dictionary of hyperparameters for the best model
    """

  
    # train and tune the model using cross-validation
    best_model, best_params, _, _, _ = vgae_tuning(data=train_data,
                                                   param_grid=param_grid,
                                                   fold_splits=train_fold_splits,
                                                    show_info=False, save_models=False, dir=results_dir)

    # test the best model on the test set
    print(f"Testing best model on test set...")
    test_auc, test_ap, test_z, test_attn_weights = test_vgae(test_data=test_data, model=best_model)

    print(f"Test AUC: {test_auc:.4f} | Test AP: {test_ap:.4f}")

    return best_model, best_params

    # compute full latent space for all nodes in the graph (train + test edges)
    print(f"Computing full latent space for all nodes in the graph...") 
    best_model.eval()
    with torch.no_grad():
        full_z, full_attn_weights = best_model.encode(data.x, data.edge_index)

    full_z_np = full_z.cpu().detach().numpy()

    print(f"Full latent space shape: {full_z_np.shape}")

    # save full latent space and attention weights
    full_z_path = result_dir + "/final_z.npy"
    full_attn_weights_path = result_dir + "/final_attn_weights.pt"
    np.save(full_z_path, full_z_np)
    torch.save(full_attn_weights, full_attn_weights_path)

    print(f"Full latent space saved to: {full_z_path}")
    print(f"Full attention weights saved to: {full_attn_weights_path}")

    print(f"Done.\n\n\n")


def run_arvga(train_data,
              train_fold_splits,
               test_data,
                 param_grid: dict,
                 results_dir: str):
    """
    Run ARVGA model on the specified dataset and disease subset.

    Parameters
    ----------
        dataset : str
            Name of the dataset to use (default is "ukbb").
        disease : str
            Disease subset to extract from the dataset (default is "CD").
        k : int
            Number of nearest neighbors for graph construction (default is 5).
        knn_metric : str
            Metric to use for k-NN graph construction (default is 'pearson').
        normalise : bool
            Whether to normalise the feature matrix before graph construction (default is False).

    Returns
    -------
        best_model: trained ARVGA model with best performance on eval_metric across all folds and hyperparameter combinations
        best_params: dictionary of hyperparameters for the best model
    """


    best_model, best_params, dir = arvga_tuning(
        data=train_data,
        param_grid=param_grid,
        fold_splits=train_fold_splits,
        dir=results_dir,
        show_info=False
    )

    # test the best model on the test set
    best_model.eval()
    with torch.no_grad():
        z_test = best_model.encode(test_data.x, test_data.edge_index)
        pos_logits = best_model.decoder(z_test, test_data.pos_edge_label_index)
        neg_logits = best_model.decoder(z_test, test_data.neg_edge_label_index)

        logits = torch.cat([pos_logits, neg_logits], dim=0)
        labels = torch.cat([torch.ones(pos_logits.size(0)), torch.zeros(neg_logits.size(0))], dim=0).to(DEVICE)

    test_auc = roc_auc_score(labels.cpu().numpy(), logits.cpu().numpy())
    test_ap = average_precision_score(labels.cpu().numpy(), logits.cpu().numpy())

    print(f"Test AUC: {test_auc:.4f} | Test AP: {test_ap:.4f}")

    return best_model, best_params
    # compute full latent space for all nodes in the graph (train + test edges)
    print(f"Computing full latent space for all nodes in the graph...")
    best_model.eval()
    with torch.no_grad():
        full_z = best_model.encode(pyg_data.x, pyg_data.edge_index)

    full_z_np = full_z.cpu().detach().numpy()

    print(f"Full latent space shape: {full_z_np.shape}")
    print(f"Full latent space saved to: {result_dir}/final_z.npy")
    np.save(result_dir / "final_z.npy", full_z_np)

    print(f"Done.\n\n\n")

# DAEGC
def run_daegc(train_data, 
              train_fold_splits, 
              test_data, 
              param_grid: dict,
              results_dir: str):
    """
    Run DAEGC model on the specified dataset and disease subset.

    Parameters
    ----------
        dataset : str
            Name of the dataset to use (default is "ukbb").
        disease : str
            Disease subset to extract from the dataset (default is "CD").
        k : int
            Number of nearest neighbors for graph construction (default is 5).
        knn_metric : str
            Metric to use for k-NN graph construction (default is 'pearson').
        normalise : bool
            Whether to normalise the feature matrix before graph construction (default is False).
    
    Returns
    -------
        best_model: trained DAEGC model with best performance on eval_metric across all folds and hyperparameter combinations
        best_params: dictionary of hyperparameters for the best model
    """

    best_model, best_params, score_dict, dir = daegc_tuning(
        data=train_data,
        fold_splits=train_fold_splits,
        param_grid=param_grid,
        show_info=False,
        dir = results_dir)
    
    # test the best model on the test set
    best_model.eval()
    with torch.no_grad():
        z_test = best_model.encode(test_data.x, test_data.edge_index, train_data.edge_index_M)
        pos_logits = best_model.decoder(z_test, test_data.pos_edge_label_index)
        neg_logits = best_model.decoder(z_test, test_data.neg_edge_label_index)

        logits = torch.cat([pos_logits, neg_logits], dim=0)
        labels = torch.cat([torch.ones(pos_logits.size(0)), torch.zeros(neg_logits.size(0))], dim=0).to(DEVICE)

    test_auc = roc_auc_score(labels.cpu().numpy(), logits.cpu().numpy())
    test_ap = average_precision_score(labels.cpu().numpy(), logits.cpu().numpy())

    print(f"Test AUC: {test_auc:.4f} | Test AP: {test_ap:.4f}")

    return best_model, best_params
    # compute full latent space and final cluster assignments for all nodes in the graph (train + test edges)
    print(f"Computing full latent space and final cluster assignments for all nodes in the graph...")
    model = DAEGC(
        in_dim=subset_features.shape[1],
        hidden_dim=best_params['hidden_dim'],
        latent_dim=best_params['latent_dim'],
        n_clusters=best_params['n_clusters'],
        heads=best_params['heads'],
        dropout=best_params['dropout']
    )

    final_labels, z_np, q_np = run_daegc_pipeline(
        model=model,
        data = pyg_data,
        n_clusters = best_params['n_clusters'],

        # pretraining
        pretrain_epochs = 150,
        pretrain_lr = best_params['pretrain_lr'],

        # finetuning
        finetune_epochs = 150,
        finetune_lr = best_params['finetune_lr'],
        beta = best_params['beta'],
        update_interval = 10,
        convergence_delta = 0.001,
        patience = 20,

        device = device
    )

    print(f"Full latent space shape: {z_np.shape}")
    print(f"Final cluster assignments shape: {final_labels.shape}")

    # confidence
    confidence = np.max(q_np, axis=1)
    print(f"Assignment confidence")
    print(f"Mean: {np.mean(confidence):.4f}")
    print(f"Low confidence (<0.5) assignments: {(confidence < 0.5).sum()} patients")
    print(f"High confidence (>0.9) assignments: {(confidence > 0.9).sum()} patients")

    # save full latent space, final cluster assignments, and soft cluster assignments
    full_z_path = results_dir + "final_z.npy"
    full_labels_path = results_dir + "final_labels.npy"
    full_q_path = results_dir + "final_q.npy"
    np.save(full_z_path, z_np)
    np.save(full_labels_path, final_labels)
    np.save(full_q_path, q_np)

    print(f"Full latent space saved to: {full_z_path}")
    print(f"Final cluster assignments saved to: {full_labels_path}")
    print(f"Soft cluster assignments saved to: {full_q_path}")

    print(f"DAEGC pipeline completed successfully.")
    print(f"Metrics: {intrinsic_metrics(z_np, final_labels)}")

    print(f"Done.\n\n\n")
