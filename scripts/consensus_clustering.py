import ibd # for changing global seed for multiple runs
from ibd.config import set_seed, SEED, DEVICE, PROJECT_ROOT, SEED_10, SEED_100, SEED_25
from ibd.data import prepare_data
from ibd.utils import create_graph, to_pyg_data, save_graph

from ibd.model_pipelines import batch_leaking_test, fit_scaler, apply_scaler

from ibd.interpretability import compute_ig_attributions_gnn, compute_ig_contributions
from ibd.training import (refit_final_model, run_epoch, get_latent_space,
                        refit_final_gnn, test_gnn, get_gnn_latent_space)
from ibd.hyperparameter_tuning import (get_cv_edge_splits, optuna_tuning,
                                       tune_hyperparameters_gnn)
from ibd.model_pipelines import get_data_loaders, batch_leaking_test

from ibd.clustering_algorithms import (three_clustering, form_consensus, 
                                       construct_latent_space_label_dict)

from ibd.utils import NumpyEncoder
import torch
from torch_geometric.transforms import RandomLinkSplit
from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score,
                             silhouette_score, calinski_harabasz_score, davies_bouldin_score)

import numpy as np
import pandas as pd
from itertools import combinations

import argparse
from datetime import datetime
import os
import json
from pathlib import Path

set_seed()

"""
Script to train models and obtain clustering results
"""

BATCH_SIZE = 32
EPOCHS = 300 # early stopping will be used, so this is the maximum number of epochs
PATIENCE = 10

AE_MODELS = ['AE', 'DAE', 'BetaVAE', 'BatchVAE']
GNN_MODELS = ['VGAE', 'ARVGA']

# CLI arguments
def parse_args():
    parser = argparse.ArgumentParser(description="Train models on specified dataset and obtain clustering results")

    parser.add_argument("--dataset", type=str, default="ibdome", 
                        choices=["ibdome", "ukb"],
                        help="Dataset to use")

    parser.add_argument("--disease", type=str, default="cd",
                        # choices=["cd", "uc", "CD", "UC", 'both'],
                        choices = ['cd', 'CD'],
                        help="Disease to use")

    parser.add_argument("--n_seeds", type=int, default=1,
                        choices=[1, 5, 10, 25, 100],
                        help="Number of random seeds to use")

    parser.add_argument("--use_saved_hyperparameters", action="store_true",
                        help="Whether to use saved models and hyperparameters instead of tuning again")

    parser.add_argument("--use_saved_z", action="store_true",
                        help="Whether to use saved latent space representations instead of computing them again")
    return parser.parse_args()

def run_full_pipeline(seed: int, dataset: str, disease: str, out_dir: Path, use_saved_models: bool = False, compute_ig: bool = True, use_saved_z: bool = False) -> dict:
    """
    Run the full pipeline for a given dataset.
    """
    ibd.config.SEED = seed
    set_seed(seed)
    print(f"Consensus Clustering for {dataset} | {disease} with seed {seed}...")
    print(f"DEVICE: {DEVICE}")

    # make dir for hyperparameters
    os.makedirs(os.path.join(out_dir, "hyperparameters"), exist_ok=True)

    id_col = "subject_id" if dataset == "ibdome" or dataset == "joint" else "id"
    
    # extract uncorrected and batch corrected features for the specific disease
    ids, corrected_features, uncorrected_features, proteins, batch_labels = prepare_data(dataset=dataset, disease=disease)
    # for dataset "ukb", corrected_features will be the same as uncorrected_features, as we don't have ComBat-corrected data for UKB

    labels_df = pd.DataFrame({f"{id_col}": ids})

    if batch_labels is None:
        print(f"No batch labels available for {dataset} | {disease}. Using uncorrected features only.")
    else:
        print(f"Batch labels for {dataset} | {disease}: {np.unique(batch_labels)}")

    if dataset == "ibdome":
        dataset_dict = {
            'bc': corrected_features,
            'u': uncorrected_features}
    
        loaders, n_batches, in_dim = get_data_loaders(dataset_dict, 
                                                        batch_labels, # np.zeros if none
                                                        batch_size=BATCH_SIZE,
                                                        seed=seed)

        views = {
            'bc': (corrected_features, *loaders['bc']),
            'u': (uncorrected_features, *loaders['u'])
        }

        model_view = {
            'AE': 'bc', 'DAE': 'bc', 'BetaVAE': 'bc'
            # 'BatchVAE': 'u', # not using since BatchVAE cannot be used for UKB
        }
    

    elif dataset == "ukb": # no need for batch-corrected models for UKB, as we don't have ComBat-corrected 
        dataset_dict = {
            'u': uncorrected_features}

        loaders, _, in_dim = get_data_loaders(dataset_dict, batch_labels, batch_size=BATCH_SIZE, seed=seed)
        fold_loaders, test_dl, trainval_dl, scaler = loaders['u']

        views = {'u': (uncorrected_features, *loaders['u'])}
        model_view = {m: 'u' for m in ['AE', 'DAE', 'BetaVAE']}

        n_batches = 1

    elif dataset == "joint":
        dataset_dict = {
            'bc': corrected_features}
        
        loaders, _, in_dim = get_data_loaders(dataset_dict, batch_labels, batch_size=BATCH_SIZE, seed=seed)

        fold_loaders, test_dl, trainval_dl, scaler = loaders['bc']

        views = {'bc': (corrected_features, *loaders['bc'])}
        model_view = {m: 'bc' for m in ['AE', 'DAE', 'BetaVAE']} # wont use batchvae for now

        n_batches = len(np.unique(batch_labels))


    print(f"in_dim: {in_dim}, n_batches: {n_batches}")


    # gnn data preparation
    k = 5
    knn_metric = 'pearson' # or cosine
    normalise = False
    self_loops = False

    feat_np = np.asarray(corrected_features, dtype=np.float32)
    gnn_scaler = fit_scaler(feat_np)
    gnn_features = apply_scaler(feat_np, *gnn_scaler)
    adj = create_graph(data=gnn_features, k=k, metric=knn_metric, normalise=normalise, self_loops=self_loops)
    print(f"Graph adjacency matrix shape: {adj.shape}")

    pyg_data = to_pyg_data(adj, features=gnn_features)
    print(f"PyG data shape: {pyg_data.size}")

    feature_source = "combat" if dataset == "ibdome" or dataset == "joint" else "uncorrected"

    save_graph(adj, pyg_data, subject_ids=ids, feature_source=feature_source,
               save_dir=out_dir)

    transform = RandomLinkSplit(num_val=0,
                                num_test=0.2,
                                is_undirected=True,
                                add_negative_train_samples=True,
                                split_labels=True)

    train_data, _, test_data = transform(pyg_data)

    train_fold_splits = get_cv_edge_splits(train_data,
                                            n_folds=5,
                                            show_info=False)

    gnn_view = (pyg_data, train_fold_splits, test_data, train_data)

    all_models = list(model_view.keys()) + GNN_MODELS

    hyperparameters_dir = os.path.join(out_dir, "hyperparameters")
    os.makedirs(hyperparameters_dir, exist_ok=True)

    if not use_saved_z:
        for model in all_models:
            print(f"\n{'='*100}\nRunning model: {model}...\n{'='*100}")

            if model in AE_MODELS:
                v = views[model_view[model]] # features, fold_loaders, test_dl, trainval_dl, scaler
                # features, fold_loaders, test_dl, trainval_dl, scaler = views[model_view[model]]

                z_np, X_t, B_t, best_model = run_ae_model(model, v, batch_labels, in_dim, n_batches, 
                                    use_saved_models, dataset, disease, seed, hyperparameters_dir)

            elif model in GNN_MODELS:
                z_np, attn_weights, best_model = run_gnn_model(model, gnn_view, use_saved_models, dataset, disease, seed, hyperparameters_dir)

                if attn_weights is not None:
                    # either attn_weights is len 2: hidden_attn_weights (list), z_attn_weights, or len 3: hidden_attn_weights (list), mu_attn_weights, logvar_attn_weights
                    if len(attn_weights) == 2:
                        hidden_attn_weights, z_attn_weights = attn_weights
                        logvar_attn_weights = None
                        mu_attn_weights = None
                    elif len(attn_weights) == 3:
                        hidden_attn_weights, mu_attn_weights, logvar_attn_weights = attn_weights
                        z_attn_weights = None
                    else:
                        raise ValueError(f"Unexpected length of attn_weights: {len(attn_weights)}. Expected 2 or 3.")

                    attn_dir = os.path.join(out_dir, f"{model.lower()}_attention_weights")
                    os.makedirs(attn_dir, exist_ok=True)
                    for i, layer_attn in enumerate(hidden_attn_weights):
                        save_attn_tuples(layer_attn, f"h{i+1}", attn_dir)

                    if z_attn_weights is not None:
                        save_attn_tuples(z_attn_weights, "z", attn_dir)
                    if mu_attn_weights is not None:
                        save_attn_tuples(mu_attn_weights, "mu", attn_dir)
                    if logvar_attn_weights is not None:
                        save_attn_tuples(logvar_attn_weights, "logvar", attn_dir)

            else:
                print(f"Model {model} not recognized. Skipping...")
                continue

            # Save the latent space to a .npy file
            z_dir = os.path.join(out_dir, f"latent_spaces")
            os.makedirs(z_dir, exist_ok=True)
            z_path = os.path.join(z_dir, f"{model.lower()}_z.npy")
            np.save(z_path, z_np)

            # compute ig attributions for feature importance
            if compute_ig:
                print(f"Computing IG attributions for {model}...")
                if model in AE_MODELS:
                    attr_df = compute_ig_contributions(best_model,
                                                        model,
                                                        X_t, 
                                                        B_t, 
                                                        n_steps=50, # 100 causes warning
                                                        protein_names=proteins)
                elif model in GNN_MODELS:
                    attr_df = compute_ig_attributions_gnn(model=best_model,
                                                            X_t=pyg_data.x,
                                                            edge_index=pyg_data.edge_index,
                                                            variational=True,
                                                            n_steps=200, # 100 causes warning
                                                            protein_names=proteins)

                # attributions are sorted by aggregated importance (l2 norm) in descending order
                attr_dir = os.path.join(out_dir, f"attribution_analysis")
                os.makedirs(attr_dir, exist_ok=True)
                attr_path = os.path.join(attr_dir, f"{model.lower()}_ig_attributions.csv")
                attr_df.to_csv(attr_path, index=False) 

                print(f"Top 10 important proteins for {model} model: {attr_df.head(10)['protein'].tolist()}")

            else:
                print(f"Not computing IG attributions for {model}...")

    # check all z's are available from the list of models
    latent_dir = os.path.join(out_dir, "latent_spaces")
    for model in all_models:
        z_path = os.path.join(latent_dir, f"{model.lower()}_z.npy")
        if not os.path.exists(z_path):
            raise FileNotFoundError(f"Latent space for {model} not found at {z_path}. Please ensure the model has been run and the latent space saved.")

    # STAGE 2: Individual Model Clustering and Consensus Clustering
    label_df, label_path = cluster_zs(all_models, labels_df, latent_dir=os.path.join(out_dir, "latent_spaces"), out_dir=out_dir)
    latent_spaces, labels = construct_latent_space_label_dict(out_dir)

    print(f"Forming consensus...")
    consensus_k, consensus_labels, consensus_info_df, coassociation_matrix, distance_matrix, linkage_matrix, pac = form_consensus(
        latent_spaces=latent_spaces,
        labels=labels,
        n_samples = corrected_features.shape[0],
        weighted=False
    )
    print(f"Consensus clustering completed with k={consensus_k}")
    print(f"{consensus_info_df.to_string(index=False)}")

    labels_df['consensus_labels'] = consensus_labels
    labels_df.to_csv(label_path, index=False)
    consensus_info_df.to_csv(os.path.join(out_dir, "consensus_info.csv"), index=False)
    np.save(os.path.join(out_dir, "coassociation_matrix.npy"), coassociation_matrix)

    print(f"Saved model labels and consensus labels to {os.path.join(out_dir, 'model_labels.csv')}")
    print(f"Consensus Clustering for {dataset} | {disease} results saved to: {out_dir}")

    # supervised evaluation of consensus labels against batch labels (ibdome only)
    if dataset == "ibdome" or dataset == "joint":
        # print(f"\n\nTesting for batch leaking in across model z's using Logistic Regression and Random Forest...")
        # latent_dir = os.path.join(out_dir, "latent_spaces")
        # batch_leakage_results = test_batch_leakage(dataset, latent_dir, batch_labels, out_dir)
    

        print(f"ARI and NMI between consensus labels and batch labels:")
        ari_consensus_batch = adjusted_rand_score(consensus_labels, batch_labels)
        nmi_consensus_batch = normalized_mutual_info_score(consensus_labels, batch_labels)
        print(f"ARI (Consensus vs Batch): {ari_consensus_batch:.4f}")
        print(f"NMI (Consensus vs Batch): {nmi_consensus_batch:.4f}\n")

    elif dataset == "ukb":
        print(f"Skipping batch leaking test for {dataset} - no batch labels available.")

    if consensus_k == -1:
        print(f"No valid consensus clustering found. Returning empty summary.")
        return {}
    
    sc = silhouette_score(distance_matrix, consensus_labels, metric='precomputed')
    chi = calinski_harabasz_score(distance_matrix, consensus_labels)
    dbi = davies_bouldin_score(distance_matrix, consensus_labels)

    consensus_summary = {
    'consensus_k': int(consensus_k),
    'pac': round(pac, 4),
    'silhouette_score': round(sc, 4),
    'calinski_harabasz_index': round(chi, 4),
    'davies_bouldin_index': round(dbi, 4)}

    if dataset != 'ukb':
        consensus_summary['ari_consensus_vs_batch'] = round(ari_consensus_batch, 4)
        consensus_summary['nmi_consensus_vs_batch'] = round(nmi_consensus_batch, 4)

    with open(os.path.join(out_dir, "consensus_summary.json"), "w") as f:
        json.dump(consensus_summary, f, indent=4, cls=NumpyEncoder)

    print(f"Consensus clustering completed for {dataset} | {disease}. \n\n\n")

    consensus_summary['consensus_labels'] = consensus_labels
    consensus_summary['model_labels_df'] = labels_df

    return consensus_summary

    return {}


def run_ae_model(model, view, batch_labels, in_dim, n_batches, use_saved_models, dataset, disease, seed, hyperparameters_dir):

    features, fold_loaders, test_dl, trainval_dl, scaler = view
    hyperparameters_path = os.path.join(hyperparameters_dir, f"{model.lower()}.json")

    print(f"{model} --- {dataset} | {disease} | seed {seed}")

    if model == 'BatchVAE':
        print(f"Using uncorrected data for {model} model.")
    else:
        print(f"Using batch-corrected (ComBat) data for {model} model.")

    print(f"Features shape: {features.shape}"
          f"Fold loaders: {len(fold_loaders)} folds | Test loader: {len(test_dl)} samples | Train+Val loader: {len(trainval_dl)} samples")

    if use_saved_models and os.path.exists(hyperparameters_path):
        print(f"Using saved hyperparameters for {model} model...")
        best_model_params = load_hyperparameters(hyperparameters_path)
    else:
        print(f"No parameters found at {hyperparameters_path}...\nHyperparameter tuning for {model}...") if use_saved_models and not os.path.exists(hyperparameters_path) else print(f"Hyperparameter tuning for {model} model...")

        best_model_params, best_score = optuna_tuning(
            model_type=model,
            fold_loaders=fold_loaders,
            n_batches=n_batches,
            input_dim=in_dim,
            n_trials=30 if model in ['AE', 'DAE'] else 100,
            epochs=EPOCHS,
            patience=PATIENCE,
            show_info=False
        )

        os.makedirs(os.path.dirname(hyperparameters_path), exist_ok=True)
        save_hyperparameters(param_grid=best_model_params,
                            model_name=model,
                            dataset=dataset,
                            disease=disease,
                            run_seed=seed,
                            dir=hyperparameters_path)

    # instantiate model with best hyperparameters and refit with train+val loader
    print(f"Refitting {model} model with best hyperparameters on the entire train+val set...")
    best_model = refit_final_model(
        model_type=model,
        trainval_loader=trainval_dl,
        input_dim=in_dim,
        hidden_dims=best_model_params['hidden_dims'],
        latent_dim=best_model_params['latent_dim'],
        dropout=best_model_params['dropout'],
        beta=best_model_params['beta'],
        noise_factor=best_model_params['noise_factor'],
        n_batches=n_batches,
        epochs=EPOCHS,
        lr=best_model_params['lr'],
        patience=PATIENCE
    )

    # evaluate on held-out test set
    print(f"Evaluating {model} model on held-out test set...")
    total_test_loss, test_recon_loss, test_kl_loss, test_mmd_loss = run_epoch(best_model, test_dl,
                                                                            optimizer=None,  # not needed for evaluation
                                                                            is_training=False)

    if model in ['AE', 'DAE']:
        print(f"Test (Reconstruction) Loss: {total_test_loss:.4f}")

    elif model in ['BetaVAE']:
        print(f"Test Loss -- Total {total_test_loss:.4f} | Recon: {test_recon_loss:.4f} | KL: {test_kl_loss:.4f}")

    elif model == 'BatchVAE':
        print(f"Test Loss -- Total {total_test_loss:.4f} | Recon: {test_recon_loss:.4f} | KL: {test_kl_loss:.4f} | MMD: {test_mmd_loss:.4f}")

    X_t = np.asarray(features, dtype=np.float32)
    X_t = apply_scaler(X_t, *scaler)  # apply the same scaler used for training
    X_t = torch.tensor(X_t, dtype=torch.float32).to(DEVICE)

    B_t = torch.FloatTensor(
        np.eye(n_batches, dtype=np.float32)[batch_labels]).to(DEVICE) if model == 'BatchVAE' else None

    z_np = get_latent_space(best_model, X_t, B_t)  # returns np.ndarray of latent representations

    return z_np, X_t, B_t, best_model


def run_gnn_model(model, gnn_view, use_saved_models, dataset, disease, seed, hyperparameters_dir):

    pyg_data, train_fold_splits, test_data, train_data = gnn_view

    hyperparameters_path = os.path.join(hyperparameters_dir, f"{model.lower()}.json")

    print(f"{model} --- {dataset} | {disease} | seed {seed}")

    if use_saved_models and os.path.exists(hyperparameters_path):
        print(f"Using saved hyperparameters for {model} model...")
        best_model_params = load_hyperparameters(hyperparameters_path)
    else:
        print(f"No parameters found at {hyperparameters_path}...\nHyperparameter tuning for {model}...") if use_saved_models and not os.path.exists(hyperparameters_path) else print(f"Hyperparameter tuning for {model} model...")

        best_model_params, best_score = tune_hyperparameters_gnn(
            model_type=model,
            data=train_data,
            fold_splits=train_fold_splits,
            in_dim=pyg_data.num_features,
            n_trials=100,
            epochs=EPOCHS,
            patience=PATIENCE,
            show_info=False
        )

        os.makedirs(os.path.dirname(hyperparameters_path), exist_ok=True)
        save_hyperparameters(param_grid=best_model_params,
                            model_name=model,
                            dataset=dataset,
                            disease=disease,
                            run_seed=seed,
                            dir=hyperparameters_path)

    # instantiate model with best hyperparameters and refit with train+val loader
    print(f"Refitting {model} model with best hyperparameters on the entire train+val set...")
    best_model = refit_final_gnn(
        model_type=model,
        train_data=train_data,
        in_dim=pyg_data.num_features,
        best_params=best_model_params,
        epochs=EPOCHS,
        patience=PATIENCE
    )

    # evaluate on held-out test set
    print(f"Evaluating {model} model on held-out test set...")
    test_gnn(
        model=best_model,
        test_data=test_data,
        beta=best_model_params.get('beta', 1.0)
    )

    z_np, attn_weights = get_gnn_latent_space(
        model=best_model,
        x=pyg_data.x,
        edge_index=pyg_data.edge_index
    )

    return z_np, attn_weights, best_model

def save_attn_tuples(attn_weights, prefix, save_dir):
    """
    Save attention weights to .npy files.
    """

    edge_index_layer, attn_layer = attn_weights
    att_np = attn_layer.mean(dim=1).detach().cpu().numpy()  # average over heads
    edge_index_np = edge_index_layer.detach().cpu().numpy()

    # Save the attention weights to .npy files
    np.save(os.path.join(save_dir, f"{prefix}_attn_weights.npy"), att_np)
    np.save(os.path.join(save_dir, f"{prefix}_edge_index.npy"), edge_index_np)

def cluster_zs(models, label_df, latent_dir, out_dir):
    """
    Cluster the latent space using KMeans, HDBSCAN, and Ward's Hierarchical Clustering.
    Save the clustering results to a CSV file.
    """
    for model_name in models:
        model_name = model_name.lower()
        z_path = os.path.join(latent_dir, f"{model_name}_z.npy")
        if os.path.exists(z_path):
            z_np = np.load(z_path)

            print(f"Clustering latent space for {model_name}...")
            kmeans_labels, hdbscan_labels, ward_labels, hdbscan_params = three_clustering(z_np, show_info=False)

            label_df[f'{model_name}_kmeans'] = kmeans_labels
            label_df[f'{model_name}_hdbscan'] = hdbscan_labels
            label_df[f'{model_name}_ward'] = ward_labels

            # save hdbscan parameters to json
            os.makedirs(os.path.join(out_dir, "hdbscan_parameters"), exist_ok=True)
            hdbscan_params_path = os.path.join(out_dir, f"hdbscan_parameters/{model_name}_hdbscan.json")
            with open(hdbscan_params_path, 'w') as f:
                json.dump(hdbscan_params, f, cls=NumpyEncoder, indent=4)
            print(f"Saved HDBSCAN parameters to {hdbscan_params_path}")

            print(f"Kmeans vs WARD comparison for {model_name}:")
            # ARI and NMI between KMeans and Ward's Hierarchical Clustering
            ari_kmeans_ward = adjusted_rand_score(kmeans_labels, ward_labels)
            nmi_kmeans_ward = normalized_mutual_info_score(kmeans_labels, ward_labels)
            print(f"ARI = {ari_kmeans_ward:.4f} | NMI = {nmi_kmeans_ward:.4f}\n")

    # save labels to CSV
    label_path = os.path.join(out_dir, "model_labels.csv")
    label_df.to_csv(label_path, index=False)
    print(f"Saved model labels to {label_path}")

    return label_df, label_path


def test_batch_leakage(dataset, latent_dir, batch_labels, out_dir):
    """
    Test for batch leakage in the latent space.
    """
    batch_leak_rows = []
    for model in os.listdir(latent_dir):
        if model.endswith("_z.npy"):
            model_name = model.split("_z.npy")[0]
            z_path = os.path.join(latent_dir, model)
            z_np = np.load(z_path)

            print(f"Testing batch leakage for {model_name}...")
            batch_leak_results = batch_leaking_test(
                z_np=z_np,
                batch_labels=batch_labels,
                seed=SEED)

            lr_mean_cv_auroc = np.mean(batch_leak_results['lr_cv_aurocs'])
            lr_mean_cv_auprc = np.mean(batch_leak_results['lr_cv_auprs'])
            rf_mean_cv_auroc = np.mean(batch_leak_results['rf_cv_aurocs'])
            rf_mean_cv_auprc = np.mean(batch_leak_results['rf_cv_auprs'])

            print(f"Batch leakage results for {model_name}:")
            print(f"LR Mean CV AUROC: {lr_mean_cv_auroc:.4f}, LR Mean CV AUPR: {lr_mean_cv_auprc:.4f}")
            print(f"RF Mean CV AUROC: {rf_mean_cv_auroc:.4f}, RF Mean CV AUPR: {rf_mean_cv_auprc:.4f}")
            print(f"LR Test AUROC: {batch_leak_results['lr_test_auroc']:.4f}, LR Test AUPR: {batch_leak_results['lr_test_aupr']:.4f}")
            print(f"RF Test AUROC: {batch_leak_results['rf_test_auroc']:.4f}, RF Test AUPR: {batch_leak_results['rf_test_aupr']:.4f}")
            print("\n")

            batch_leak_rows.append({
                'model': model_name,

                'lr_mean_cv_auroc': round(lr_mean_cv_auroc, 4),
                'lr_std_cv_auroc': round(np.std(batch_leak_results['lr_cv_aurocs']), 4),
                'lr_mean_cv_aupr': round(lr_mean_cv_auprc, 4),
                'lr_std_cv_aupr': round(np.std(batch_leak_results['lr_cv_auprs']), 4),
                'lr_test_auroc': round(batch_leak_results['lr_test_auroc'], 4),
                'lr_test_aupr': round(batch_leak_results['lr_test_aupr'], 4),


                'rf_mean_cv_auroc': round(rf_mean_cv_auroc, 4),
                'rf_std_cv_auroc': round(np.std(batch_leak_results['rf_cv_aurocs']), 4),
                'rf_mean_cv_aupr': round(rf_mean_cv_auprc, 4),
                'rf_std_cv_aupr': round(np.std(batch_leak_results['rf_cv_auprs']), 4),
                'rf_test_auroc': round(batch_leak_results['rf_test_auroc'], 4),
                'rf_test_aupr': round(batch_leak_results['rf_test_aupr'], 4)

            })
            print("\n")

    batch_leak_df = pd.DataFrame(batch_leak_rows)
    batch_leak_df.to_csv(os.path.join(out_dir, f"{dataset}_batch_leak.csv"), index=False)
    print(f"Batch leakage results saved to {os.path.join(out_dir, f'{dataset}_batch_leak.csv')}")

    return batch_leak_df

def main():

    args = parse_args()

    dataset = args.dataset
    n_seeds = args.n_seeds
    disease_arg = args.disease.upper()

    use_saved_models = args.use_saved_hyperparameters
    used_saved_z = args.use_saved_z

    if dataset not in ['ibdome', 'ukb', 'joint']:
        raise ValueError(f"Dataset {dataset} not supported. Please choose from: ibdome, ukb, joint.")

    print(f"Running consensus clustering on {dataset.upper()} dataset")


    if n_seeds == 1:
        seeds = [42] # for testing purposes, can be changed back to the full list of seeds
    elif n_seeds == 5:
        seeds = [1, 42, 20, 30, 50]
    elif n_seeds == 10:
        seeds = SEED_10
    elif n_seeds == 25:
        seeds = SEED_25
        assert len(seeds) == 25, "SEED_25 should contain 25 seeds."
    elif n_seeds == 100:
        seeds = SEED_100
        assert len(seeds) == 100, "SEED_100 should contain 100 seeds."

    if disease_arg == 'BOTH':
        diseases = ['CD', 'UC']
    elif disease_arg in ['CD', 'UC']:
        diseases = [disease_arg] # ['CD'] or ['UC']
    else:
        raise ValueError(f"Disease {disease_arg} not supported. Please choose from: CD, UC, both.")

    for disease in diseases:
        runs = []
        n_empty_runs = 0
        print(f"Running {len(seeds)} times for {dataset} | {disease} with different seeds: {seeds}")
        for seed in seeds:
            if seed == 42:
                dir = os.path.join(PROJECT_ROOT, "outputs", "model_results", f"seed_{seed}", f"{dataset}", f"{dataset}_{disease}")
            else:
                if len(seeds) > 10:
                    # overwriting same directory for all other seeds
                    dir = os.path.join(PROJECT_ROOT, "outputs", "model_results", f"last_seed", f"{dataset}", f"{dataset}_{disease}")
                else:
                    dir = os.path.join(PROJECT_ROOT, "outputs", "model_results", f"seed_{seed}", f"{dataset}", f"{dataset}_{disease}")
            os.makedirs(dir, exist_ok=True)
            compute_ig = True if seed == 42 else False  # only compute IG for the first seed to save time
            run_result = run_full_pipeline(seed=seed, dataset=dataset, disease=disease, out_dir=dir, 
                                           use_saved_models=use_saved_models, compute_ig=False, use_saved_z=used_saved_z)

            if run_result:  # only append if run_result is not empty
                runs.append(run_result)
            else:
                n_empty_runs += 1
                print(f"Run for seed {seed} returned empty results. Skipping this run.")
        ks = [run_results['consensus_k'] for run_results in runs]
        pacs = [run_results['pac'] for run_results in runs]
        print(f"Consensus k values across {len(seeds)} runs for {dataset} | {disease}: {ks}")
        print(f"PAC values across {len(seeds)} runs for {dataset} | {disease}: {pacs}")

        if len(seeds) > 1:
            print(f"Mean consensus k for {dataset} | {disease}: {np.mean(ks):.4f} +/- {np.std(ks):.4f}")
            print(f"Mean PAC for {dataset} | {disease}: {np.mean(pacs):.4f} +/- {np.std(pacs):.4f}")

            if dataset != 'ukb':
                print(f"ARI (consensus, batch) values across {len(seeds)} runs for {dataset} | {disease}: {[run_results['ari_consensus_vs_batch'] for run_results in runs]}")
                mean_ari_consensus_vs_batch = np.mean([run_results['ari_consensus_vs_batch'] for run_results in runs])
                std_ari_consensus_vs_batch = np.std([run_results['ari_consensus_vs_batch'] for run_results in runs])
                print(f"Mean ARI (consensus, batch) across {len(seeds)} runs for {dataset} | {disease}: {mean_ari_consensus_vs_batch:.4f} +/- {std_ari_consensus_vs_batch:.4f}")

                print(f"NMI (consensus, batch) values across {len(seeds)} runs for {dataset} | {disease}: {[run_results['nmi_consensus_vs_batch'] for run_results in runs]}")
                mean_nmi_consensus_vs_batch = np.mean([run_results['nmi_consensus_vs_batch'] for run_results in runs])
                std_nmi_consensus_vs_batch = np.std([run_results['nmi_consensus_vs_batch'] for run_results in runs])
                print(f"Mean NMI (consensus, batch) across {len(seeds)} runs for {dataset} | {disease}: {mean_nmi_consensus_vs_batch:.4f} +/- {std_nmi_consensus_vs_batch:.4f}")

            pairwise_aris = [
                adjusted_rand_score(i['consensus_labels'], j['consensus_labels'])
                for i, j in combinations(runs, 2)
            ]

            print(f"Pairwise ARI values across runs for {dataset} | {disease}: {pairwise_aris}")
            print(f"Mean pairwise ARI for {dataset} | {disease}: {np.mean(pairwise_aris):.4f} +/- {np.std(pairwise_aris):.4f}")

            pairwise_nmis = [
                normalized_mutual_info_score(i['consensus_labels'], j['consensus_labels'])
                for i, j in combinations(runs, 2)
            ]
            print(f"Pairwise NMI values across runs for {dataset} | {disease}: {pairwise_nmis}")
            print(f"Mean pairwise NMI for {dataset} | {disease}: {np.mean(pairwise_nmis):.4f} +/- {np.std(pairwise_nmis):.4f}")

            # write json summary of all runs for this disease
            summary = {
                'dataset': dataset,
                'disease': disease,
                'seeds': seeds,
                'n_runs': len(runs),
                'n_empty_runs': n_empty_runs,
                'consensus_k_values': ks,
                'mean_consensus_k': np.mean(ks),
                'std_consensus_k': np.std(ks),
                'pac_values': pacs,
                'mean_pac': np.mean(pacs),
                'std_pac': np.std(pacs),
                'pairwise_ari_values': pairwise_aris,
                'mean_pairwise_ari': np.mean(pairwise_aris),
                'std_pairwise_ari': np.std(pairwise_aris),
                'pairwise_nmi_values': pairwise_nmis,
                'mean_pairwise_nmi': np.mean(pairwise_nmis),
                'std_pairwise_nmi': np.std(pairwise_nmis)
            } 

            if dataset != 'ukb':
                  summary['ari_consensus_vs_batch_values'] = [run_results['ari_consensus_vs_batch'] for run_results in runs]
                  summary['mean_ari_consensus_vs_batch'] = mean_ari_consensus_vs_batch
                  summary['std_ari_consensus_vs_batch'] = std_ari_consensus_vs_batch
                  summary['nmi_consensus_vs_batch_values'] = [run_results['nmi_consensus_vs_batch'] for run_results in runs]
                  summary['mean_nmi_consensus_vs_batch'] = mean_nmi_consensus_vs_batch
                  summary['std_nmi_consensus_vs_batch'] = std_nmi_consensus_vs_batch

            # for each float value, round to 4 decimal places for better readability
            for key in summary:
                if isinstance(summary[key], float):
                    summary[key] = round(summary[key], 4)
                elif isinstance(summary[key], list):
                    summary[key] = [round(x, 4) if isinstance(x, float) else x for x in summary[key]]

            summary_path = os.path.join(PROJECT_ROOT, "outputs", "model_results", f"{dataset}_{disease}_seed_summaries.json")

            with open(summary_path, "w") as f:
                    json.dump(summary, f, indent=4, cls=NumpyEncoder)


def save_hyperparameters(param_grid: dict,
                         model_name: str,
                         dataset: str,
                         disease: str, 
                         run_seed: int,
                         dir: str):
    """
    Save hyperparameters and scores to JSON file for validation on IBDome dataset.
    """


    payload = {
        "model": model_name,
        "dataset": dataset,
        "disease": disease,
        "run_seed": run_seed,
        "best_params": param_grid
    }

    with open(dir, "w") as f:
        json.dump(payload, f, indent=4, cls=NumpyEncoder)

    print(f"Save hyperparameters for {model_name} on {dataset} | {disease} to {dir}")

def load_hyperparameters(file_path: str):
    """
    Load hyperparameters and scores from JSON file.
    """
    with open(file_path, "r") as f:
        payload = json.load(f)

    return payload['best_params']

if __name__ == "__main__":
    print(f"Running consensus clustering script on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    main()