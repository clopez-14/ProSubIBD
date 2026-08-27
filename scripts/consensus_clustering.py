from ibd.config import set_seed, SEED, DEVICE, PROJECT_ROOT
from ibd.data import prepare_data
from ibd.utils import create_graph, to_pyg_data

from ibd.model_pipelines import batch_leaking_test

from ibd.interpretability import compute_ig_attributions_gnn, aggregate_protein_importance, compute_ig_contributions
from ibd.training import (refit_final_model, run_epoch, get_latent_space,
                        refit_final_gnn, test_gnn, get_gnn_latent_space)
from ibd.hyperparameter_tuning import (get_cv_edge_splits, optuna_tuning,
                                       tune_hyperparameters_gnn)
from ibd.model_pipelines import get_data_loaders, batch_leaking_test

from ibd.clustering_algorithms import (MAX_K, three_clustering, form_consensus, 
                                       construct_latent_space_label_dict,
                                       consensus_k_selection, rank_models, weighted_coassociation_matrix)

from ibd.utils import is_reproducible
import torch
from torch_geometric.transforms import RandomLinkSplit
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

import numpy as np
import pandas as pd

import argparse
from datetime import datetime
import os
import json
import subprocess # to run dea.R 

set_seed()

"""
Script to train models and obtain clustering results
"""

BATCH_SIZE = 32
EPOCHS = 100
PATIENCE = 10

# CLI arguments
def parse_args():
    parser = argparse.ArgumentParser(description="Train models on specified dataset and obtain clustering results")

    parser.add_argument("--dataset", type=str, default="ibdome", 
                        choices=["ibdome"],
                        help="Dataset to use")
    return parser.parse_args()


def main():

    args = parse_args()

    dataset = args.dataset

    if dataset not in ['ibdome']:
        raise ValueError(f"Dataset {dataset} not supported. Please choose from: ibdome")

    print(f"Running consensus clustering on {dataset.upper()} dataset")

    k = 5
    knn_metric = 'cosine'
    normalise = False
    self_loops = False

    ibdome_batch_map = {
        'ibdome_berlin': 0,
        'ibdome_erlangen': 1,
    }

    for disease in ['CD', 'UC']:

        print(f"Modelling and Computing Consensus for -- {dataset.upper()} | {disease.upper()}")
        print(f"Loading dataset: {disease} | {dataset}")

        datetime_str = datetime.now().strftime("%Y%m%d-%H%M")
        results_dir = str(PROJECT_ROOT) + "/outputs/model_results/" + f"{dataset}_{disease}/{datetime_str}/"
        # make directory if it doesn't exist
        os.makedirs(results_dir, exist_ok=True)
        
        # extract uncorrected and batch corrected features for the specific disease
        ids, corrected_features, uncorrected_features, proteins, batch_labels = prepare_data(dataset=dataset, disease=disease)

        labels_df = pd.DataFrame({"subject_id": ids})


        # ae_models = ['AE', 'DAE', 'BetaVAE', 'BatchVAE']

        # labels_df = ae_pipeline(
        #     ae_models=ae_models,
        #     batch_corrected_features=corrected_features,
        #     uncorrected_features=uncorrected_features,
        #     batch_labels=batch_labels,
        #     protein_names=proteins,
        #     labels_df=labels_df,
        #     results_dir=results_dir)

        # # compute adjancency matrix
        # adj = create_graph(data=corrected_features,
        #                 k=k,
        #                 metric=knn_metric,
        #                 normalise=normalise,
        #                 self_loops=self_loops)
        # print(f"Adjacency metric shape {adj.shape}")

        # # convert to PyG object for models
        # pyg_data = to_pyg_data(adj=adj, 
        #                     features=corrected_features)

        # pyg_data = pyg_data.to(DEVICE)
        
        # print(f"PyG data shape: {pyg_data.size}")

        # # labels_df = gnn_pipeline(
        # #     pyg_data=pyg_data,
        # #     labels_df=labels_df,
        # #     results_dir=results_dir,
        # # )

        # gnn_models = ["VGAE", "ARVGA"]

        # transform = RandomLinkSplit(num_val=0,
        #                             num_test=0.2,
        #                             is_undirected=True,
        #                             add_negative_train_samples=True,
        #                             split_labels=True)
                
        # train_data, _, test_data = transform(pyg_data)
    
        # train_fold_splits = get_cv_edge_splits(train_data,
        #                                         n_folds=5,
        #                                         show_info=False)
    

        # for gnn in gnn_models:
        #     print(f"{gnn.upper()} Hyperparameter Tuning and Training")
        #     best_params, best_score = tune_hyperparameters_gnn(
        #         model_type=gnn,
        #         data=train_data,
        #         fold_splits=train_fold_splits,
        #         in_dim=pyg_data.num_features,
        #         n_trials=100,
        #         n_splits=5,
        #         epochs=100,
        #         patience=10,
        #         show_info=True
        #     )

        #     print(f"Best hyperparameters for {gnn}: {best_params}")
        #     print(f"Refitting final {gnn} model on the entire training set with best hyperparameters...")
        #     final_model = refit_final_gnn(
        #         model_type=gnn,
        #         train_data=train_data,
        #         in_dim = pyg_data.num_features,
        #         best_params=best_params,
        #         epochs=100,
        #         patience=10)

        #     print(f"Evaluating final {gnn} model on the test set...")
        #     test_gnn(
        #         model=final_model,
        #         test_data=test_data,
        #         beta=best_params.get('beta', 1.0))

        #     z_np, attn_weights = get_gnn_latent_space(
        #         model=final_model,
        #         x=pyg_data.x,
        #         edge_index=pyg_data.edge_index)

        #     z_path = results_dir + f"{gnn.lower()}_z.npy"
        #     np.save(z_path, z_np)
        #     print(f"Saved latent space for {gnn} at {z_path}")

        #     # compute ig attributions for the GNN model
        #     print(f"Computing IG attributions for {gnn}...")
        #     attr_df = compute_ig_attributions_gnn(
        #         final_model, pyg_data.x, pyg_data.edge_index,
        #         n_steps=150, protein_names=proteins)

        #     attr_path = results_dir + f"{gnn.lower()}_ig_attributions.csv"
        #     attr_df.to_csv(attr_path, index=False)

        #     aggregated_importance_df = aggregate_protein_importance(
        #         attr_df,
        #         method='l2')
        #     aggregated_importance_df.to_csv(results_dir + f"{gnn.lower()}_aggregated_importance.csv", index=False)


        #     # clustering
        #     kmeans_labels, hdbcsan_labels, ward_labels = three_clustering(z_np, show_info=False)
        #     labels_df[f"{gnn.lower()}_kmeans"] = kmeans_labels
        #     labels_df[f"{gnn.lower()}_hdbscan"] = hdbcsan_labels
        #     labels_df[f"{gnn.lower()}_ward"] = ward_labels

        #     print(f"Comparing clsutering results between kmeans and ward for {gnn}...")
        #     ari_kmeans_ward = adjusted_rand_score(kmeans_labels, ward_labels)
        #     nmi_kmeans_ward = normalized_mutual_info_score(kmeans_labels, ward_labels)
    
        #     # ari = 1 indicates perfect agreement between the two clustering results, while a value of 0 indicates random labeling. Negative values indicate less agreement than expected by chance.
        #     print(f"Adjusted Rand Index (KMeans vs Ward): {ari_kmeans_ward:.4f}")
        #     # nmi = 1 indicates perfect agreement between the two clustering results, while a value of 0 indicates no mutual information. Negative values indicate less agreement than expected by chance.
        #     print(f"Normalized Mutual Information (KMeans vs Ward): {nmi_kmeans_ward:.4f}")
        all_models = ['AE', 'DAE', 'BetaVAE', 'BatchVAE', 'VGAE', 'ARVGA']
        gnn_models = {'VGAE', 'ARVGA', 'DAEGC'}.union({'vgae', 'arvga', 'daegc'})
        ae_models = {'AE', 'DAE', 'VAE', 'BetaVAE', 'BatchVAE'}.union({'ae', 'dae', 'vae', 'betavae', 'batchvae'})
    
        bc_loaders, u_loaders, n_batches, in_dim = get_data_loaders(
            batch_corrected_features=corrected_features,
            uncorrected_features=uncorrected_features,
            batch_labels=batch_labels,
            batch_size=BATCH_SIZE
        )
    
        # batch-corrected loaders for AE models, uncorrected loaders for BatchVAE
        bc_fold_loaders, bc_test_dl, bc_trainval_dl = bc_loaders
        u_fold_loaders, u_test_dl, u_trainval_dl = u_loaders
    
        ae_model_loaders = {
            'AE': (bc_fold_loaders, bc_trainval_dl),
            'DAE': (bc_fold_loaders, bc_trainval_dl),
            'VAE': (bc_fold_loaders, bc_trainval_dl),
            'BetaVAE': (bc_fold_loaders, bc_trainval_dl),
            'BatchVAE': (u_fold_loaders, u_trainval_dl)
        }
    
        # gnn data preparation
        k = 5
        knn_metric = 'cosine'
        normalise = False
        self_loops = False
        adj = create_graph(data=corrected_features, k=k, metric=knn_metric, normalise=normalise, self_loops=self_loops)
        print(f"Graph adjacency matrix shape: {adj.shape}")
    
        pyg_data = to_pyg_data(adj, features=corrected_features)
        print(f"PyG data shape: {pyg_data.size}")
    
        transform = RandomLinkSplit(num_val=0,
                                    num_test=0.2,
                                    is_undirected=True,
                                    add_negative_train_samples=True,
                                    split_labels=True)
    
        train_data, _, test_data = transform(pyg_data)
    
        train_fold_splits = get_cv_edge_splits(train_data,
                                                n_folds=5,
                                                show_info=False)
    
    
        for model in all_models:
            print(f"\n{'='*100}\nRunning model: {model}...\n{'='*100}")
            if model in ae_models:
                fold_loaders, trainval_dl = ae_model_loaders[model]
                test_dl = bc_test_dl if model != 'BatchVAE' else u_test_dl
                if model == 'BatchVAE':
                    print(f"Using uncorrected data for {model} model.")
                else:
                    print(f"Using batch-corrected (ComBat) data for {model} model.")
    
                print(f"Hyperparameter tuning for {model} model...")
    
                if model in ['AE', 'DAE', 'VAE']:
                    n_trials = 30
                elif model in ['BetaVAE', 'BatchVAE']:
                    n_trials = 100
    
                best_model_params, best_score = optuna_tuning(
                    model_type=model,
                    fold_loaders=fold_loaders,
                    n_batches=n_batches,
                    input_dim=in_dim,
                    n_trials=n_trials,
                    epochs=EPOCHS,
                    patience=PATIENCE,
                    show_info=False
                )
    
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
    
                elif model in ['VAE', 'BetaVAE']:
                    print(f"Test Loss -- Total {total_test_loss:.4f} | Recon: {test_recon_loss:.4f} | KL: {test_kl_loss:.4f}")
    
                elif model == 'BatchVAE':
                    print(f"Test Loss -- Total {total_test_loss:.4f} | Recon: {test_recon_loss:.4f} | KL: {test_kl_loss:.4f} | MMD: {test_mmd_loss:.4f}")
    
                if model == 'BatchVAE':
                    X_t = torch.tensor(uncorrected_features, dtype=torch.float32).to(DEVICE)
                    B_t = torch.FloatTensor(np.eye(n_batches)[batch_labels]).to(DEVICE)
                else:
                    X_t = torch.tensor(corrected_features, dtype=torch.float32).to(DEVICE)
                    B_t = None
    
                z_np = get_latent_space(best_model, X_t, B_t)  # returns np.ndarray of latent representations
    
            elif model in gnn_models:
                best_model_params, best_score = tune_hyperparameters_gnn(
                    model_type=model,
                    data =train_data,
                    fold_splits=train_fold_splits,
                    in_dim=pyg_data.num_features,
                    n_trials = 100,
                    epochs=EPOCHS,
                    patience=PATIENCE,
                    show_info=False
                )
    
                print(f"Best hyperparameters for {model}: {best_model_params}")
                print(f"Refitting final {model} model on the entire training set with best hyperparameters...")
                best_model = refit_final_gnn(
                    model_type=model,
                    train_data=train_data,
                    in_dim=pyg_data.num_features,
                    best_params =best_model_params,
                    epochs=EPOCHS,
                    patience=PATIENCE
                )
    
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
    
            else:
                print(f"Model {model} not recognized. Skipping...")
                continue
    
    
            model_lower = model.lower()
            z_path = os.path.join(results_dir, f"{model_lower}_z.npy")
            np.save(z_path, z_np)
    
            # compute ig attributions for feature importance
            print(f"Computing IG attributions for {model}...")
            if model in ae_models:
                attr_df = compute_ig_contributions(best_model, model, X_t, B_t, protein_names=proteins)
            elif model in gnn_models:
                attr_df = compute_ig_attributions_gnn(model=best_model,
                                                        X_t=pyg_data.x,
                                                        edge_index=pyg_data.edge_index,
                                                        variational=True,
                                                        n_steps=100,
                                                        protein_names=proteins)
    
            importance_df = aggregate_protein_importance(attr_df, method='l2')  # already sorted by importance
    
            attr_dir = os.path.join(results_dir, f"{model_lower}_ig_attributions.csv")
            attr_df.to_csv(attr_dir, index=False)
            importance_dir = os.path.join(results_dir, f"{model_lower}_aggregated_importance.csv")
            importance_df.to_csv(importance_dir, index=False)
    
            print(f"Top 10 important proteins for {model} model: {importance_df.head(10)['protein'].tolist()}")
    
            # Three clustering methods on latent representations
            kmeans_labels, hdbscan_labels, ward_labels = three_clustering(z_np, show_info=False)
            labels_df[f'{model_lower}_kmeans'] = kmeans_labels
            labels_df[f'{model_lower}_hdbscan'] = hdbscan_labels
            labels_df[f'{model_lower}_ward'] = ward_labels
    
            # ward and kmeans comparison
            print("Comparing clustering results between KMeans and Ward's Hierarchical Clustering...")
            ari_kmeans_ward = adjusted_rand_score(kmeans_labels, ward_labels)
            nmi_kmeans_ward = normalized_mutual_info_score(kmeans_labels, ward_labels)
    
            # ari = 1 indicates perfect agreement between the two clustering results, while a value of 0 indicates random labeling. Negative values indicate less agreement than expected by chance.
            print(f"Adjusted Rand Index (KMeans vs Ward): {ari_kmeans_ward:.4f}")
            # nmi = 1 indicates perfect agreement between the two clustering results, while a value of 0 indicates no mutual information. Negative values indicate less agreement than expected by chance.
            print(f"Normalized Mutual Information (KMeans vs Ward): {nmi_kmeans_ward:.4f}")
    
            print(f"Finished {model} latent space and clustering...")

        labels_df.to_csv(results_dir + "model_labels.csv", index=False)
        latent_spaces, labels = construct_latent_space_label_dict(results_dir)

        print(f"Forming consensus...")
        consensus_labels, consensus_info_df, coassociation_matrix = form_consensus(
            latent_spaces=latent_spaces,
            labels=labels,
            n_samples = corrected_features.shape[0]
        )

        print(f"{consensus_info_df.to_string(index=False)}")

        print(f"Consensus clustering completed")

        labels_df['consensus_labels'] = consensus_labels

        labels_df.to_csv(results_dir + "model_labels.csv", index=False)
        consensus_info_df.to_csv(results_dir + "consensus_info.csv", index=False)
        np.save(results_dir + "coassociation_matrix.npy", coassociation_matrix)

        print(f"Saved model labels and consensus labels to {results_dir + 'model_labels.csv'}")

        print(f"Consensus Clustering for {dataset} | {disease} results saved to: {results_dir}")

        print(f"\n\nTesting for batch leaking in across model z's...")
        for model in all_models:
            z_path = results_dir + f"{model.lower()}_z.npy"
            if not os.path.exists(z_path):
                print(f"Latent space for {model} not found at {z_path}. Skipping batch leaking test.")
                continue

            print(f"Testing batch leaking for {model}...")
            batch_leaking_test(
                z_np=np.load(results_dir + f"{model}_z.npy"),
                batch_labels=batch_labels)
            print("\n")

        print(f"ARI and NMI between consensus labels and batch labels:")
        ari_consensus_batch = adjusted_rand_score(consensus_labels, batch_labels)
        nmi_consensus_batch = normalized_mutual_info_score(consensus_labels, batch_labels)
        print(f"ARI (Consensus vs Batch): {ari_consensus_batch:.4f}")
        print(f"NMI (Consensus vs Batch): {nmi_consensus_batch:.4f}\n")


        print(f"Consensus Clustering and DEA completed for {dataset} | {disease}...")

    print(f"Consensus clustering completed for both diseases in {dataset} dataset.")

    # run DEA in R script - requires both diseases to have been processed and consensus labels saved
    print(f"Running DEA in R script...")
    r_script_path = PROJECT_ROOT / "scripts" / "dea.R"
    subprocess.run(["Rscript", str(r_script_path), dataset], check=True)

def save_hyperparameters(param_grid: dict,
                         model_name: str,
                         dataset: str,
                         disease: str, 
                         dir: str):
    """
    Save hyperparameters and scores to JSON file for validation on IBDome dataset.
    """


    payload = {
        "model": model_name,
        "dataset": dataset,
        "disease": disease,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "best_params": param_grid
    }

    with open(dir, "w") as f:
        json.dump(payload, f, indent=4)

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