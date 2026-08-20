from ibd.daegc_phases import run_daegc_pipeline
from ibd.models import DAEGC
from ibd.utils import intrinsic_metrics
from ibd.config import set_seed, DEVICE

from ibd.hyperparameter_tuning import vgae_tuning, daegc_tuning, arvga_tuning
from ibd.training import test_vgae, train_vgae
from ibd.clustering_algorithms import kmeans_tuning, hdbscan_tuning, ward_tuning, rank_models, weighted_coassociation_matrix


# External imports
import numpy as np
import pandas as pd
import torch
from torch_geometric.transforms import RandomLinkSplit
from torch_geometric.data import Data

from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.cluster import AgglomerativeClustering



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



def run_kmeans(latent_space: np.ndarray, 
               show_info: bool):

    """
    Run k-means clustering on the latent space and return the best cluster assignments based on silhouette score.

    Parameters
    ----------
        latent_space : np.ndarray
            The latent space representations of the data points.
        show_info : bool
            Whether to print information about the clustering process.

    Returns
    -------
        kmeans_labels : np.ndarray
            The cluster assignments for each data point in the latent space.
    """
    
    k, kmeans_labels = kmeans_tuning(latent_space, show_info)
    metrics = intrinsic_metrics(latent_space, kmeans_labels)

    metric_mapping = {
        'sc': 'SC',
        'chi': 'CHI',
        'dbi': 'DBI'
    }

    print(f"SC: {metrics['sc']:.4f} | CHI: {metrics['chi']:.4f} | DBI: {metrics['dbi']:.4f}")

    return kmeans_labels

def run_hdbscan(latent_space: np.ndarray,
                show_info: bool):
    """
    Run HDBSCAN clustering on the latent space and return the cluster assignments and soft labels.

    Parameters
    ----------
        latent_space : np.ndarray
            The latent space representations of the data points.
        show_info : bool
            Whether to print information about the clustering process.

    Returns
    -------
        hdbscan_labels : np.ndarray
            The cluster assignments for each data point in the latent space.
        soft_labels : np.ndarray
            The soft cluster assignments (probabilities) for each data point in the latent space.
    """
    hdbscan_labels, soft_labels, _, _, _ = hdbscan_tuning(latent_space, show_info)

    metric_mapping = {
        'sc': 'SC',
        'chi': 'CHI',
        'dbi': 'DBI'
    }

    if hdbscan_labels is None:
        print("HDBSCAN did not find any clusters. Setting all labels to -1.")
        # set -1 for all labels
        hdbscan_labels = np.full(latent_space.shape[0], -1)
        soft_labels = np.full(latent_space.shape[0], -1)
    else:
        print(f"Raw metrics:")
        raw_metrics = intrinsic_metrics(latent_space, hdbscan_labels)
        print(f"SC: {raw_metrics['sc']:.4f} | CHI: {raw_metrics['chi']:.4f} | DBI: {raw_metrics['dbi']:.4f}")

        print(f"Excluding noise:")
        mask = hdbscan_labels != -1
        z_clean = latent_space[mask]
        hdbscan_labels_clean = hdbscan_labels[mask]
        no_noise_metrics = intrinsic_metrics(z_clean, hdbscan_labels_clean)
        print(f"SC: {no_noise_metrics['sc']:.4f} | CHI: {no_noise_metrics['chi']:.4f} | DBI: {no_noise_metrics['dbi']:.4f}")

        print(f"Soft labels:")
        soft_metrics = intrinsic_metrics(latent_space, soft_labels)
        print(f"SC: {soft_metrics['sc']:.4f} | CHI: {soft_metrics['chi']:.4f} | DBI: {soft_metrics['dbi']:.4f}")

    return hdbscan_labels, soft_labels

def run_ward(latent_space: np.ndarray,
             show_info: bool):
    """
    Run Ward's hierarchical clustering on the latent space and return the best cluster assignments based on silhouette score.

    Parameters
    ----------
        latent_space : np.ndarray
            The latent space representations of the data points.
        show_info : bool
            Whether to print information about the clustering process.

    Returns
    -------
        ward_labels : np.ndarray
            The cluster assignments for each data point in the latent space.
    """

    k, ward_labels = ward_tuning(latent_space, show_info)

    metrics = intrinsic_metrics(latent_space, ward_labels)



    print(f"SC: {metrics['sc']:.4f} | CHI: {metrics['chi']:.4f} | DBI: {metrics['dbi']:.4f}")

    return ward_labels

def three_clustering(latent_space: np.ndarray, show_info: bool):
    """
    Run k-means, HDBSCAN, and Ward's clustering on the latent space and return the cluster assignments.

    Parameters
    ----------
        latent_space : np.ndarray
            The latent space representations of the data points.
        show_info : bool
            Whether to print information about the clustering process.

    Returns
    -------
        kmeans_labels : np.ndarray
            The cluster assignments from k-means clustering.
        hdbscan_labels : np.ndarray
            The cluster assignments from HDBSCAN clustering.
        ward_labels : np.ndarray
            The cluster assignments from Ward's hierarchical clustering.
    """
    print(f"Running three clustering algorithms on the latent space...")

    print(f"k-means...")
    kmeans_labels = run_kmeans(latent_space, show_info)
    print(f"HDBSCAN...")
    hdbscan_labels, soft_labels = run_hdbscan(latent_space, show_info)
    print(f"Ward...")
    ward_labels = run_ward(latent_space, show_info)

    return kmeans_labels, hdbscan_labels, ward_labels


def construct_latent_space_label_dict(dir, has_daegc=True):
    """
    Construct dictionary of latent spaces from saved .npy files in the specified directory.
    with keys as model names and values as latent space arrays.
    """

    latent_spaces = {}
    for file in os.listdir(dir):
        if file.endswith("_z.npy"):
            model_name = file.split("_z.npy")[0]
            latent_space = np.load(os.path.join(dir, file))
            latent_spaces[model_name] = latent_space

    model_names = list(latent_spaces.keys())

    labels_df = pd.read_csv(dir / "model_labels.csv")

    # label_df columns should have model_kmeans, model_hdbscan, model_ward
    labels = {}
    clustering_methods = ['kmeans', 'hdbscan', 'ward']
    for model, method in itertools.product(model_names, clustering_methods):
        col_name = f"{model}_{method}"
        if col_name in labels_df.columns:
            labels[col_name] = labels_df[col_name].values
        else:
            raise ValueError(f"Warning: {col_name} not found in labels_df columns.")

    if has_daegc:
        # add daegc labels to labels dict
        if 'daegc' in model_names:
            if 'daegc' in labels_df.columns:
                labels['daegc'] = labels_df['daegc'].values
            else:
                raise ValueError(f"Warning: daegc not found in labels_df columns.")
    return latent_spaces, labels

def form_consensus(latent_spaces: dict, labels: dict, n_samples: int):
    """
    Form a consensus clustering from multiple clustering models using a weighted co-association matrix.

    Parameters
    ----------
        latent_spaces : dict
            A dictionary where keys are model names and values are the corresponding latent space representations (np.ndarray).
        labels : dict
            A dictionary where keys are model names and values are the corresponding cluster assignments (np.ndarray).
        n_samples : int
            The number of samples in the dataset.

    Returns
    -------
        consensus_labels : np.ndarray
            The consensus cluster assignments for each data point in the dataset.
    """
    weights, scores = rank_models(latent_spaces, labels)

    coassociation_matrix = weighted_coassociation_matrix(labels, weights, n_samples)

    print("Forming consensus clustering using weighted co-association matrix...")
    print(f"Shape of coassociation matrix {coassociation_matrix.shape}")

    distance_matrix = 1 - coassociation_matrix


    param_grid = {
        'n_clusters': [2,3,4]
    }
    best_score = -np.inf

    print(f"Scanning k (2 to 4) for agglomerative clustering based on SC...")
    for n_clusters in param_grid['n_clusters']:
        agg_clustering = AgglomerativeClustering(n_clusters=n_clusters, metric='precomputed', linkage='average')
        consensus_labels = agg_clustering.fit_predict(distance_matrix)

        metrics = intrinsic_metrics(distance_matrix, consensus_labels)

        if metrics['sc'] > best_score:
            best_score = metrics['sc']
            best_n_clusters = n_clusters
            best_consensus_labels = consensus_labels

    print(f"Best number of clusters: {best_n_clusters} with SC: {best_score:.4f}")
    print(f"Metrics for distance_matrix and consensus labels: ")
    print(intrinsic_metrics(distance_matrix, consensus_labels))

    print(f"Metrics for models and consensus labels:")
    for model in latent_spaces.keys():
        metrics = intrinsic_metrics(latent_spaces[model], consensus_labels)
        print(f"{model}: {metrics}\n")

    return consensus_labels + 1