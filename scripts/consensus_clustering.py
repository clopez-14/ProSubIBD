from ibd.config import set_seed, SEED, get_device, PROJECT_ROOT
from ibd.models import to_pyg_data
from ibd.hyperparameter_tuning import get_cv_edge_splits
from ibd.data import extract_subset, load_data
from ibd.utils import create_graph, intrinsic_metrics
from ibd.modelling import run_arvga, run_daegc, run_vgae, run_hdbscan, run_kmeans, run_ward, form_consensus
from ibd.daegc_phases import initialize_centroids, finetune, get_clusters

from ibd.ae_training import get_latent_space
from ibd.ae_hyperparameter_tuning import tune_hyperparameters

import torch
from torch_geometric.transforms import RandomLinkSplit
from torch.utils.data import TensorDataset, DataLoader, random_split

import numpy as np
import pandas as pd

import argparse
from datetime import datetime
import os
import json
import itertools

set_seed()

"""
Script to train models and obtain clustering results
"""

# CLI arguments
def parse_args():
    parser = argparse.ArgumentParser(description="Train models on specified dataset and obtain clustering results")

    parser.add_argument("--dataset", type=str, default="ibdome", 
                        choices=["ibdome"],
                        help="Dataset to use")
    return parser.parse_args()


def full_ae_pipeline(
        subset_features: np.ndarray,
        batch_labels: np.ndarray,
        batch_size: int,
        labels_df: pd.DataFrame,
        results_dir: str
) -> pd.DataFrame:
    """
    Run the full pipeline for training AE models and obtaining clustering results.

    Parameters
    ----------
        subset_features (np.ndarray):
            Feature matrix for the subset of data.
        batch_labels (np.ndarray):
            Array containing batch labels for the subset of data.
        labels_df (pd.DataFrame):
            DataFrame containing subject IDs 
    Returns
    -------
        labels_df (pd.DataFrame):
            DataFrame containing subject IDs and clustering labels from different models.
    """
    print(f"Running full AE pipeline")
    device = get_device()

    if batch_labels is not None:
        n_batches = len(np.unique(batch_labels))
        B_t = torch.tensor(np.eye(n_batches)[batch_labels], dtype=torch.float32).to(device)
    else:
        n_batches = None
        B_t = None


    X_t = torch.tensor(subset_features, dtype=torch.float32).to(device)
    n_samples = X_t.shape[0]

    # 20% for testing
    n_test = int(0.2 * n_samples)

    n_train = n_samples - n_test # 80%
    n_val = int(0.2 * n_train) # 20% of training
    n_train = n_train - n_val # remaining for training

    print(f"Total samples: {n_samples}")
    print(f"n_train = {n_train} | n_val = {n_val} | n_test = {n_test}")

    train_dataset, val_dataset, test_dataset = random_split(TensorDataset(X_t, B_t), [n_train, n_val, n_test],
                                                                            generator=torch.Generator().manual_seed(SEED))

    train_dl = DataLoader(train_dataset, 
                          batch_size=batch_size, 
                          shuffle=True, drop_last=True)

    val_dl = DataLoader(val_dataset,
                        batch_size=batch_size,
                        shuffle=False, drop_last=False)

    test_dl = DataLoader(test_dataset,
                         batch_size=batch_size,
                         shuffle=False, drop_last=False)

    in_dim = X_t.shape[1]

    parm_grid = {
        'latent_dim': [4, 8],
        'hidden_dims': [[32, 16], [16, 8], [32], [16], [8]],
        'dropout': [0, 0.2],
        'lr': [0.001],
        'beta': [0.001, 0.01, 0.1, 1, 10, 20],
        'noise_factor': [0.1, 0.2, 0.3, 0.4, 0.5]  # Only used for DAE
    }


    for model in ['AE', 'DAE', 'VAE', 'BetaVAE', 'BatchVAE']:
        print(f"Training {model} model...")
        best_model = tune_hyperparameters(
            model_type=model,
            train_dl=train_dl,
            val_dl=val_dl,
            n_batches=n_batches,
            input_dim=in_dim,
            param_grid=parm_grid,
            epochs=100,
            patience=10,
            show_info=False
        )

        # Evaluate on test set
        best_model.eval()
        test_loss = 0.0
        with torch.no_grad():
            for (xb, bb) in test_dl:
                xb = xb.to(device)
                bb = bb.to(device)
                if model == 'BatchVAE':
                    x_reconstructed, mu, logvar, z = best_model(xb, bb)
                    loss = best_model.loss(xb, x_reconstructed, mu, logvar)
                elif model in ['VAE', 'BetaVAE']:
                    x_reconstructed, mu, logvar, z = best_model(xb)
                    loss = best_model.loss(xb, x_reconstructed, mu, logvar)
                elif model == 'DAE':
                    x_reconstructed, z = best_model(xb, training=False)
                    loss = best_model.loss(xb, x_reconstructed)
                else:
                    x_reconstructed, z = best_model(xb)
                    loss = best_model.loss(xb, x_reconstructed)

                test_loss += loss.item()

        test_loss /= len(test_dl.dataset)
        print(f"Best {model} model test loss: {test_loss:.4f}")

        z_np = get_latent_space(best_model, X_t, B_t)

        # Save latent representations to file
        latent_dir = str(results_dir) + f'/{model.lower()}_z.npy'
        np.save(latent_dir, z_np)

        # Perform clustering on the latent representations
        # KMeans
        kmeans_labels = run_kmeans(z_np, show_info=False)
        labels_df[f'{model.lower()}_kmeans'] = kmeans_labels

        # HDBSCAN
        hdbscan_labels, hdbscan_soft_labels = run_hdbscan(z_np, show_info=False)
        labels_df[f'{model.lower()}_hdbscan'] = hdbscan_labels
        labels_df[f'{model.lower()}_hdbscan_soft'] = hdbscan_soft_labels
        # Ward's Hierarchical Clustering
        ward_labels = run_ward(z_np, show_info=False)
        labels_df[f'{model.lower()}_ward'] = ward_labels

    return labels_df




def main():

    args = parse_args()

    dataset = args.dataset

    print(f"Running consensus clustering on {dataset.upper()} dataset")

    
    vgae_param_grid ={
        'hidden_dims': [[32, 8], [16, 8], [16]],
        'latent_dim': [8, 4], 
        'heads': [1, 2, 4], 
        'dropout': [0.0, 0.2],
        'concat': [True, False],
        'variational': [True, False],
        'beta': [0.1, 1.0, 5.0], # weight on KL divergence loss for VGAE, ignored for GAE
        'lr': [0.001],
    }


    daegc_param_grid = {
        "hidden_dim": [32, 16, 8],
        "latent_dim": [8, 4],
        "n_clusters": [2, 3, 4], # meaningful clusters
        "heads": [1, 2, 4],
        "dropout": [0.0, 0.2],
        "pretrain_lr": [0.001],
        "finetune_lr": [0.0001],
        "beta": [0.001, 0.01, 0.1, 1, 10, 20],
    }

    arvga_param_grid = {
        'hidden_dim': [32, 16, 8],
        'latent_dim': [8, 4],
        'variational': [True, False],
        'heads': [1, 2], # heads*hidden_dim <= in_dim
        'discriminator_hidden_dim': [16, 32],
        'dropout': [0.0, 0.2],
        'lr_encoder': [0.001],
        'lr_discriminator': [0.001]
    }

    k = 5
    knn_metric = 'cosine'
    normalise = False
    self_loops = False

    device = get_device()

    id_col = 'subject_id' if dataset == 'ibdome' else None
    disease_col = 'disease' if dataset == 'ibdome' else None

    for disease in ['CD', 'UC']:

        print(f"Modelling and Computing Consensus for -- {dataset.upper()} | {disease.upper()}")
        print(f"Loading dataset: {disease} | {dataset}")

        datetime_str = datetime.now().strftime("%Y%m%d-%H%M")
        results_dir = str(PROJECT_ROOT) + "/outputs/model_results/" + f"{dataset}_{disease}/{datetime_str}/"
        # make directory if it doesn't exist
        os.makedirs(results_dir, exist_ok=True)
        
        # extract subset 
        subset_df = extract_subset(dataset=dataset, disease=disease, format='pandas', features_only=False)


        # save ids for saving labels to df later
        ids = subset_df[[id_col]].copy()

        metadata = load_data(source=dataset, dataset='metadata', raw=True)
        merged_df = subset_df.merge(metadata[[id_col, 'dataset']], on=id_col, how='inner')
        batches = merged_df[[id_col, 'dataset']].copy()

        if dataset == 'ibdome':
            batch_mapping = {
                'ibdome_berlin': 0,
                'ibdome_erlangen': 1,
            }
        else:
            batch_mapping = None

        batches = batches.replace({'dataset': batch_mapping})
        batch_labels = batches['dataset'].values
        batch_labels = batch_labels.astype(int)

        # extract features only
        subset_features = subset_df.drop(columns=[id_col, disease_col])
        subset_features = subset_features.values # np 
        print(f"Subset shape: {subset_features.shape}")

        labels_df = full_ae_pipeline(
            subset_features=subset_features,
            batch_labels=batch_labels,
            batch_size=32,
            labels_df=ids,
            results_dir=results_dir)

        # compute adjancency matrix
        adj = create_graph(data=subset_features,
                        k=k,
                        metric=knn_metric,
                        normalise=normalise,
                        self_loops=self_loops)
        print(f"Adjacency metric shape {adj.shape}")

        # convert to PyG object for models
        pyg_data = to_pyg_data(adj=adj, 
                            features=subset_features, 
                            compute_M=True # for daegc
                            )

        pyg_data = pyg_data.to(device)
        
        print(f"PyG data shape: {pyg_data.size}")

        # split data into train and test edges - all models will train on the same set
        transform = RandomLinkSplit(
            num_val = 0,
            num_test = 0.2,
            is_undirected=True,
            add_negative_train_samples= False,
            split_labels=True
        )

        train_data, _, test_data = transform(pyg_data)

        print(f"Total edges in full dataset: {pyg_data.edge_index.size(1) // 2}")  # Since the graph is undirected, divide by 2 to get unique edges
        print(f"Train: {train_data.keys}")
        print(f"Number of training (+val) edges: {train_data.pos_edge_label_index.size(1)}")
        print(f"Test: {test_data.keys}")
        print(f"Number of positive test edges: {test_data.pos_edge_label_index.size(1)}")
        print(f"Number of negative test edges: {test_data.neg_edge_label_index.size(1)}")

        

        with open(results_dir + "INFO.txt", "w") as f:
            f.write(f"{'='*100}\n")
            f.write(f"Running daegc.py on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Tuning only daegc model, not knn graph construction\n")
            f.write(f"{k}-NN graph constructed using {knn_metric} metric, normalise={normalise}, self_loops={self_loops}\n")
            f.write(f"Dataset: {dataset} | Disease: {disease}\n")
            f.write(f"{'='*100}\n")
            f.write(f"Number of samples: {subset_features.shape[0]} | Number of features: {subset_features.shape[1]}\n")
            f.write(f"Train edges: {train_data.pos_edge_label_index.size(1)} | Test edges: {test_data.pos_edge_label_index.size(1)}\n")
            f.write(f"Device: {device}\n")
            f.write(f"{'='*100}\n")

        # Compute fold splits so all models train on the same splits
        train_fold_splits = get_cv_edge_splits(train_data, device=device,
                                            n_folds=5,
                                            random_state=SEED,
                                            show_info=False)

        # Train VGAE model
        print(f"Running VGAE...")
        vgae_model, vgae_params = run_vgae(train_data = train_data,
                            train_fold_splits = train_fold_splits,
                test_data = test_data,
                param_grid=vgae_param_grid,
                results_dir=results_dir,
                device=device)
        
        # save hyperparameters to JSON file
        # vgae_params_path = save_hyperparameters(param_grid=vgae_params,
        #                     model_name="vgae",
        #                     dataset=dataset,
        #                     disease=disease)

        # Get latent space from training on full dataset
        vgae_model = vgae_model.to(device)
        vgae_model.eval()
        with torch.no_grad():
            vgae_z, full_attn_weights = vgae_model.encode(pyg_data.x, pyg_data.edge_index)

        vgae_z_np = vgae_z.cpu().detach().numpy()

        print(f"VGAE latent space dimensions: {vgae_z_np.shape}")
        # Save
        np.save(results_dir + "vgae_z.npy", vgae_z_np)
        torch.save(full_attn_weights, results_dir + "vgae_attn_weights.pt")
        
        print(f"VGAE latent space saved...")

        # Clustering
        print(f"Clustering VGAE z with K means...")
        vgae_kmeans_labels = run_kmeans(vgae_z_np, show_info=False)

        print(f"Clustering VGAE z with HDBSCAN...")
        vgae_hdbscan_labels, vgae_soft_labels = run_hdbscan(vgae_z_np, show_info=False)

        print(f"VGAE + Clustering Complete...")

        # Train DAEGC model
        print(f"\n\nRunning DAEGC...")
        daegc_model, daegc_params = run_daegc(train_data=train_data,
                                            train_fold_splits = train_fold_splits,
                                            test_data = test_data,
                param_grid=daegc_param_grid,
                results_dir = results_dir,
                device=device)
        
        # daegc_params_path = save_hyperparameters(param_grid=daegc_params,
        #                     model_name="daegc",
        #                     dataset=dataset,
        #                     disease=disease)

        daegc_model = daegc_model.to(device)
        # initalise labels and fine tune model again on full dataset
        daegc_initial = initialize_centroids(daegc_model,
                                            data=pyg_data,
                                            n_clusters = daegc_params['n_clusters'],
                                            device = device)
        daegc_model = finetune(
            model = daegc_model,
            data = pyg_data,
            initial_labels = daegc_initial,
            epochs = 150,
            lr = daegc_params['finetune_lr'],
            beta = daegc_params['beta'],
            update_interval = 10,
            convergence_delta = 0.001,
            patience = 20,
            device = device
        )
        
        daegc_labels, daegc_z_np, daegc_q_np = get_clusters(
            model = daegc_model,
            data = pyg_data
        )

        print(f"DAEGC Latent space shape: {daegc_z_np.shape}")
        print(f"Final cluster assignments shape: {daegc_labels.shape}")

        # DAEGC confidence using Q
        confidence = np.max(daegc_q_np, axis=1)
        print(f"Assignment confidence")
        print(f"Mean: {np.mean(confidence):.4f}")
        print(f"Low confidence (<0.5) assignments: {(confidence < 0.5).sum()} patients")
        print(f"High confidence (>0.9) assignments: {(confidence > 0.9).sum()} patients")

        # save full latent space, final cluster assignments, and soft cluster assignments
        np.save(results_dir + "daegc_z.npy", daegc_z_np)
        np.save(results_dir + "daegc_labels.npy", daegc_labels)
        np.save(results_dir + "daegc_q.npy", daegc_q_np)

        print(f"DAEGC latent space, labels and q saved...")

        print(f"Intrinsic metrics for DAEGC clustering:")
        daegc_metrics = intrinsic_metrics(daegc_z_np, daegc_labels)
        for metric in daegc_metrics.keys():
            print(f"{metric}: {daegc_metrics[metric]}")

        print(f"DAEGC completed successfully.")


        # Train arvga
        print(f"\n\nRunning ARVGA...")
        arvga_model, arvga_params = run_arvga(train_data = train_data,
                train_fold_splits = train_fold_splits,
                test_data = test_data,
                param_grid=arvga_param_grid,
                results_dir=results_dir,
                device=device)
        
        # save hyperparameters to JSON file
        # arvga_params_path = save_hyperparameters(param_grid=arvga_params,
        #                     model_name="arvga",
        #                     dataset=dataset,
        #                     disease=disease)

        # Compute full set
        arvga_model = arvga_model.to(device)
        arvga_model.eval()
        with torch.no_grad():
            arvga_z = arvga_model.encode(pyg_data.x, pyg_data.edge_index)

        arvga_z_np = arvga_z.cpu().detach().numpy()
        print(f"ARVGA latent space shape: {arvga_z_np.shape}")

        # Save
        np.save(results_dir + "arvga_z.npy", arvga_z_np)
        
        # Clustering
        print(f"Clustering ARVGA z with K means...")
        arvga_kmeans_labels = run_kmeans(arvga_z_np, show_info=False)

        print(f"Clustering ARVGA z with HDBSCAN...")
        arvga_hdbscan_labels, arvga_soft_labels = run_hdbscan(arvga_z_np, show_info=False)

        print(f"Finished running ARVGA for {disease}.\n\n")

        # Save all to a pandas df
        ids['vgae_kmeans'] = vgae_kmeans_labels
        ids['vgae_hdbscan'] = vgae_hdbscan_labels
        ids['vgae_hdbscan_soft'] = vgae_soft_labels

        ids['daegc'] = daegc_labels

        ids['arvga_kmeans'] = arvga_kmeans_labels
        ids['arvga_hdbscan'] = arvga_hdbscan_labels
        ids['arvga_hdbscan_soft'] = arvga_soft_labels

        

        ae_z = np.load(results_dir + "ae_z.npy")
        dae_z = np.load(results_dir + "dae_z.npy")
        vae_z = np.load(results_dir + "vae_z.npy")
        betavae_z = np.load(results_dir + "betavae_z.npy")
        batchvae_z = np.load(results_dir + "batchvae_z.npy")

        # Compute consensus labels
        latent_spaces = {
            'ae_kmeans': ae_z,
            'ae_hdbscan': ae_z,
            'ae_ward': ae_z,

            'dae_kmeans': dae_z,
            'dae_hdbscan': dae_z,
            'dae_ward': dae_z,

            'vae_kmeans': vae_z,
            'vae_hdbscan': vae_z,
            'vae_ward': vae_z,

            'betavae_kmeans': betavae_z,
            'betavae_hdbscan': betavae_z,
            'betavae_ward': betavae_z,

            'batchvae_kmeans': batchvae_z,
            'batchvae_hdbscan': batchvae_z,
            'batchvae_ward': batchvae_z,

            'vgae_kmeans': vgae_z_np,
            'vgae_hdbscan': vgae_z_np,

            'daegc': daegc_z_np,

            'arvga_kmeans': arvga_z_np,
            'arvga_hdbscan': arvga_z_np
        }

        labels = {
            'ae_kmeans': labels_df['ae_kmeans'].values,
            'ae_hdbscan': labels_df['ae_hdbscan'].values,
            'ae_ward': labels_df['ae_ward'].values,

            'dae_kmeans': labels_df['dae_kmeans'].values,
            'dae_hdbscan': labels_df['dae_hdbscan'].values,
            'dae_ward': labels_df['dae_ward'].values,

            'vae_kmeans': labels_df['vae_kmeans'].values,
            'vae_hdbscan': labels_df['vae_hdbscan'].values,
            'vae_ward': labels_df['vae_ward'].values,

            'betavae_kmeans': labels_df['betavae_kmeans'].values,
            'betavae_hdbscan': labels_df['betavae_hdbscan'].values, 
            'betavae_ward': labels_df['betavae_ward'].values,

            'batchvae_kmeans': labels_df['batchvae_kmeans'].values,
            'batchvae_hdbscan': labels_df['batchvae_hdbscan'].values,
            'batchvae_ward': labels_df['batchvae_ward'].values,

            'vgae_kmeans': vgae_kmeans_labels,
            'vgae_hdbscan': vgae_hdbscan_labels,

            'daegc': daegc_labels,

            'arvga_kmeans': arvga_kmeans_labels,
            'arvga_hdbscan': arvga_hdbscan_labels
        }

        consensus_labels = form_consensus(
            latent_spaces=latent_spaces,
            labels=labels,
            n_samples = subset_features.shape[0]
        )

        print(f"Consensus clustering completed")

        ids['consensus_labels'] = consensus_labels

        ids.to_csv(results_dir + "model_labels.csv", index=False)

        print(f"{dataset} | {disease} results saved to: {results_dir}")

def save_hyperparameters(param_grid: dict,
                         model_name: str,
                         dataset: str,
                         disease: str):
    """
    Save hyperparametesr and scores to JSON file for validation on IBDome dataset.
    """


    payload = {
        "model": model_name,
        "dataset": dataset,
        "disease": disease,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "best_params": param_grid
    }

    device = get_device()
    device = "cpu" if device.type == "cpu" else "gpu"
    file_path = str(PROJECT_ROOT) + f"/outputs/model_results/{device}_{model_name}_{dataset}_{disease}_hyperparameters.json"


    with open(file_path, "w") as f:
        json.dump(payload, f, indent=4)

    print(f"Save hyperparameters for {model_name} on {dataset} | {disease} to {file_path}")

    return file_path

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