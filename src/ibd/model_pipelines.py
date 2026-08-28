from ibd.config import PROJECT_ROOT, set_seed, DEVICE, SEED

from ibd.daegc_phases import initialize_centroids, finetune, get_clusters

from ibd.utils import intrinsic_metrics, create_graph, to_pyg_data

from ibd.training import (get_latent_space, refit_final_model, run_epoch,
                          refit_final_gnn, test_gnn, get_gnn_latent_space)

from ibd.interpretability import compute_ig_contributions, aggregate_protein_importance
from ibd.hyperparameter_tuning import (get_cv_edge_splits, tune_hyperparameters, optuna_tuning,
                                       tune_hyperparameters_gnn)

from ibd.modelling import run_vgae, run_arvga, run_daegc

from ibd.clustering_algorithms import three_clustering

import torch
from torch.utils.data import DataLoader, TensorDataset
from torch_geometric.transforms import RandomLinkSplit

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from ibd.interpretability import (compute_ig_attributions_gnn, 
                                  analyse_attention,
                                  permutation_test_attention,
                                  plot_attention_network)

from ibd.dec import run_dec_ae

from sklearn.metrics import silhouette_score

import numpy as np
import pandas as pd
import os

BATCH_SIZE = 32
EPOCHS = 100
PATIENCE = 10

set_seed()

def make_data_loader(dataset: TensorDataset, batch_size: int, shuffle: bool = True, drop_last: bool = True):
    """
    Function to create a data loader for a given dataset.
    """
    generator = torch.Generator().manual_seed(SEED)

    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, 
                      drop_last=drop_last, generator=generator)

def get_data_loaders(batch_corrected_features: np.ndarray,
                     uncorrected_features: np.ndarray,
                     batch_labels: np.ndarray,
                     batch_size: int):
    """
    Function to create data loaders for AE models.

    All AE models except BatchVAE will use batch-corrected features, while BatchVAE will use uncorrected features and batch labels.
    """
    # for batch vae
    if batch_labels is not None:
        n_batches = len(np.unique(batch_labels))
        B_t = torch.FloatTensor(
            np.eye(n_batches)[batch_labels]
        ).to(DEVICE)
    else:
        print(f"Batch labels are None")
        n_batches = None
        B_t = None

    X_t = torch.tensor(batch_corrected_features, dtype=torch.float32).to(DEVICE)
    UX_t = torch.tensor(uncorrected_features, dtype=torch.float32).to(DEVICE)
    empty_tensor = torch.empty(0).to(DEVICE)

    n_samples = X_t.shape[0]

    # 20% for testing
    indices = np.arange(n_samples)
    trainval_idx, test_idx = train_test_split(indices,
                                        test_size=0.2,
                                        random_state=SEED,
                                        stratify=batch_labels)

    X_test, UX_test, B_test = X_t[test_idx], UX_t[test_idx], B_t[test_idx]

    X_trainval, UX_trainval, B_trainval = X_t[trainval_idx], UX_t[trainval_idx], B_t[trainval_idx]
    strat_key_trainval = batch_labels[trainval_idx]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    bc_fold_loaders = [] # batch-corrected fold loaders
    u_fold_loaders = [] # uncorrected fold loaders
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_trainval, strat_key_trainval)):
        bc_train_ds = TensorDataset(X_trainval[train_idx], B_trainval[train_idx])
        bc_val_ds = TensorDataset(X_trainval[val_idx], B_trainval[val_idx]) 
        train_dl = make_data_loader(bc_train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
        val_dl = make_data_loader(bc_val_ds, batch_size=batch_size, shuffle=False, drop_last=False)

        u_train_ds = TensorDataset(UX_trainval[train_idx], B_trainval[train_idx])
        u_val_ds = TensorDataset(UX_trainval[val_idx], B_trainval[val_idx])
        u_train_dl = make_data_loader(u_train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
        u_val_dl = make_data_loader(u_val_ds, batch_size=batch_size, shuffle=False, drop_last=False)


        bc_fold_loaders.append((train_dl, val_dl))
        u_fold_loaders.append((u_train_dl, u_val_dl))

    # test loaders
    bc_test_ds = TensorDataset(X_test, B_test) # batch info not needed for batch-corrected data
    bc_test_dl = make_data_loader(bc_test_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    u_test_ds = TensorDataset(UX_test, B_test) # batch info not needed for uncorrected data
    u_test_dl = make_data_loader(u_test_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    # for refitting the final model, use the entire trainval set
    bc_trainval_ds = TensorDataset(X_trainval, B_trainval) # batch info not needed for batch-corrected data
    bc_trainval_dl = make_data_loader(bc_trainval_ds, batch_size=batch_size, shuffle=True, drop_last=True)

    u_trainval_ds = TensorDataset(UX_trainval, B_trainval)
    u_trainval_dl = make_data_loader(u_trainval_ds, batch_size=batch_size, shuffle=True, drop_last=True)

    in_dim = X_t.shape[1]

    print(f"Batch-corrected features shape: {batch_corrected_features.shape}")
    print(f"Uncorrected features shape: {uncorrected_features.shape}")
    print(f"Number of unique batches: {n_batches}")
    print(f"Input dimension: {in_dim}")
    print(f"Batch size (for tuning): {batch_size}")
    print(f"Number of samples: {n_samples}")
    print(f"Train+Val samples: {len(trainval_idx)}")
    print(f"Test samples: {len(test_idx)}")

    # with open(os.path.join(results_dir, "INFO.txt"), "a") as f:
    #     f.write(f"Batch-corrected features shape: {batch_corrected_features.shape}\n")
    #     f.write(f"Uncorrected features shape: {uncorrected_features.shape}\n")
    #     f.write(f"Number of unique batches: {n_batches}\n")
    #     f.write(f"Input dimension: {in_dim}\n")
    #     f.write(f"Batch size (for tuning): {batch_size}\n")
    #     f.write(f"Number of samples: {n_samples}\n")
    #     f.write(f"Train+Val samples: {len(trainval_idx)}\n")
    #     f.write(f"Test samples: {len(test_idx)}\n")

    return (bc_fold_loaders, bc_test_dl, bc_trainval_dl), (u_fold_loaders, u_test_dl, u_trainval_dl), n_batches, in_dim


def batch_leaking_test(z_np: np.ndarray, batch_labels: np.ndarray):
    """
    Function to test if batch information is leaking into the latent space representations.

    Parameters
    ----------
        z_np (np.ndarray):
            Latent space representations.
        batch_labels (np.ndarray):
            Batch labels corresponding to the samples.

    Returns
    -------
        lr_metrics (dict):
            Dictionary containing the AUROC and AUPR scores for Logistic Regression.
        rf_metrics (dict):
            Dictionary containing the AUROC and AUPR scores for Random Forest Classifier.

    """

    # testing if BATCH can be predicted from z - is batch leaking in latent space?
    z_train, z_test, b_train, b_test = train_test_split(z_np, batch_labels, test_size=0.2, random_state=SEED, stratify=batch_labels)

    print(f"Logistic Regression:")
    lr = LogisticRegression(max_iter=1000, random_state=SEED)
    lr_aucrocs = cross_val_score(lr, z_train, b_train, cv=5, scoring='roc_auc')
    lr_auprs = cross_val_score(lr, z_train, b_train, cv=5, scoring='average_precision')
    print(f"CV-Scores -- AUROC = {np.mean(lr_aucrocs):.4f} +/- {np.std(lr_aucrocs):.4f} | AUPR = {np.mean(lr_auprs):.4f} +/- {np.std(lr_auprs):.4f}")

    # testing on held-out test set
    lr.fit(z_train, b_train)
    lr_b_pred_proba = lr.predict_proba(z_test)[:, 1]
    lr_test_auroc = roc_auc_score(b_test, lr_b_pred_proba)
    lr_test_aupr = average_precision_score(b_test, lr_b_pred_proba)
    print(f"Test Scores -- AUROC = {lr_test_auroc:.4f} | AUPR = {lr_test_aupr:.4f}")

    # Random Forest Classifier
    print(f"Random Forest Classifier:")
    rf = RandomForestClassifier(n_estimators=100, random_state=SEED)
    rf_aucrocs = cross_val_score(rf, z_train, b_train, cv=5, scoring='roc_auc') 
    rf_auprs = cross_val_score(rf, z_train, b_train, cv=5, scoring='average_precision')
    print(f"CV-Scores -- AUROC = {np.mean(rf_aucrocs):.4f} +/- {np.std(rf_aucrocs):.4f} | AUPR = {np.mean(rf_auprs):.4f} +/- {np.std(rf_auprs):.4f}")

    # testing on held-out test set
    rf.fit(z_train, b_train)
    rf_b_pred_proba = rf.predict_proba(z_test)[:, 1]
    rf_test_auroc = roc_auc_score(b_test, rf_b_pred_proba)
    rf_test_aupr = average_precision_score(b_test, rf_b_pred_proba)
    print(f"Test Scores -- AUROC = {rf_test_auroc:.4f} | AUPR = {rf_test_aupr:.4f}")

    return {
        'lr_cv_aurocs': lr_aucrocs,
        'lr_cv_auprs': lr_auprs,
        'lr_test_auroc': lr_test_auroc,
        'lr_test_aupr': lr_test_aupr,
        'rf_cv_aurocs': rf_aucrocs,
        'rf_cv_auprs': rf_auprs,
        'rf_test_auroc': rf_test_auroc,
        'rf_test_aupr': rf_test_aupr
    }


def ae_pipeline(
    ae_models: list, # models part of consensus
    batch_corrected_features: np.ndarray,
    uncorrected_features: np.ndarray,
    batch_labels: np.ndarray,
    protein_names: list,
    labels_df: pd.DataFrame,
    results_dir: str
) -> pd.DataFrame:
    """
    Pipeline for autoencoder models

    Parameters
    ----------
        ae_models (list):
            List of autoencoder models to be trained. Options include 'AE', 'DAE', 'VAE', 'BetaVAE', and 'BatchVAE'.
        batch_corrected_features (np.ndarray):
            Batch-corrected feature matrix to be used for training AE, DAE, VAE, and BetaVAE models.
        uncorrected_features (np.ndarray):
            Uncorrected feature matrix to be used only for BatchVAE 
        batch_labels (np.ndarray):
            Batch labels.
        labels_df (pd.DataFrame):
            DataFrame containing the labels.
        results_dir (str):
            Directory to save the results.
    """

    bc_loaders, u_loaders, n_batches, in_dim = get_data_loaders(
        batch_corrected_features=batch_corrected_features,
        uncorrected_features=uncorrected_features,
        batch_labels=batch_labels,
        batch_size=BATCH_SIZE
    )

    bc_fold_loaders, bc_test_dl, bc_trainval_dl = bc_loaders

    u_fold_loaders, u_test_dl, u_trainval_dl = u_loaders


    model_loaders = {
        'AE': (bc_fold_loaders, bc_trainval_dl),
        'DAE': (bc_fold_loaders, bc_trainval_dl),
        'VAE': (bc_fold_loaders, bc_trainval_dl),
        'BetaVAE': (bc_fold_loaders, bc_trainval_dl),
        'BatchVAE': (u_fold_loaders, u_trainval_dl)
    }

    for model in ae_models:
        
        param_grid = {
        'latent_dim': [4, 8],
        'hidden_dims': [[32, 16], [16, 8], [32], [16], [8]],
        'dropout': [0, 0.2],
        'lr': [0.001],
        'beta': [0.001, 0.01, 0.1, 1, 10, 100], # Only used for BetaVAE and BatchVAE
        'noise_factor': [0.3, 0.4, 0.5], # Only used for DAE
        'mmd_weight': [0.3, 0.5, 0.7]  # Only used for BatchVAE
        }

        if model not in ['BetaVAE', 'BatchVAE']:
            if model == 'VAE':
                param_grid['beta'] = [1]  # set beta to -1 for VAE since it's not used
            else:
                param_grid['beta'] = [-1]  # set beta to -1 for AE, DAE, VAE since it's not used

        if model not in ['DAE']:
            param_grid['noise_factor'] = [-1]  # set noise_factor to -1 for AE, VAE, BetaVAE, BatchVAE since it's not used

        if model not in ['BatchVAE']:
            param_grid['mmd_weight'] = [-1]  # set mmd_weight to -1 for AE, DAE, VAE, BetaVAE since it's not used

        print(f"\nTraining {model} model...")

        # get batch-corrected or uncorrected fold loaders and trainval loader based on the model type
        fold_loaders, trainval_dl = model_loaders[model]
        test_dl = bc_test_dl if model != 'BatchVAE' else u_test_dl
        if model == 'BatchVAE':
            print(f"Using uncorrected data for {model} model.")
        else:
            print(f"Using batch-corrected data for {model} model.")

        # tune hyperparameters
        print(f"Hyperparameter tuning for {model} model...")
        # best_model_params, best_val_loss = tune_hyperparameters(
        #     fold_loaders=fold_loaders,
        #     n_batches=n_batches,
        #     input_dim=in_dim,
        #     param_grid=param_grid,
        #     model_type=model,
        #     epochs=100,
        #     patience=10,
        #     show_info=False
        # )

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
            epochs=100,
            lr=0.001,
            patience=10
        )

        # evalute on held-out test set
        print(f"Evaluating {model} model on held-out test set...")

        total_test_loss, test_recon_loss, test_kl_loss, test_mmd_loss = run_epoch(best_model, test_dl, 
                                                                     optimizer=None, # not needed for evaluation
                                                                     is_training=False)

        if model in ['AE', 'DAE']:
            print(f"Test (Reconstruction) Loss: {total_test_loss:.4f}")

        elif model in ['VAE', 'BetaVAE']:
            print(f"Test Loss -- Total {total_test_loss:.4f} | Recon: {test_recon_loss:.4f} | KL: {test_kl_loss:.4f}")

        elif model == 'BatchVAE':
            print(f"Test Loss -- Total {total_test_loss:.4f} | Recon: {test_recon_loss:.4f} | KL: {test_kl_loss:.4f} | MMD: {test_mmd_loss:.4f}")

        model_lower = model.lower()

        # get latent representations for the entire dataset
        if model == 'BatchVAE':
            X_t = torch.tensor(uncorrected_features, dtype=torch.float32).to(DEVICE)
            B_t = torch.FloatTensor(np.eye(n_batches)[batch_labels]).to(DEVICE)
        else:
            X_t = torch.tensor(batch_corrected_features, dtype=torch.float32).to(DEVICE)
            B_t = None

        z_np = get_latent_space(best_model, X_t, B_t) # returns np.ndarray of latent representations

        # save latent space representations to file
        latent_dir = str(results_dir) + f'/{model_lower}_z.npy'
        np.save(latent_dir, z_np)

        # model interpretability - feature importance for each latent dimension
        print(f"Computing feature importance for {model} model using Integrative Gradients...")

        # for protein names
        attr_df = compute_ig_contributions(best_model, model, X_t, B_t, protein_names=protein_names)

        importance_df = aggregate_protein_importance(attr_df, method='l2') # already sorted by importance

        attr_dir = str(results_dir) + f'/{model_lower}_ig_attributions.csv'
        attr_df.to_csv(attr_dir, index=False)
        importance_dir = str(results_dir) + f'/{model_lower}_aggregated_importance.csv' 
        importance_df.to_csv(importance_dir, index=False)

        print(f"Top 10 important proteins for {model} model: {importance_df.head(10)['protein'].tolist()}")

        # perform clustering on the latent representations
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

        # has at least one set of valid labels
        has_valid = False
        if len(np.unique(kmeans_labels)) > 1 or len(np.unique(ward_labels)) > 1 or len(np.unique(hdbscan_labels)) > 1:
            has_valid = True

        # take n_clusters from highest silhouette score
        if has_valid:
            print(f"Applying DEC on {model} model latent representations...")
            kmeans_sc = silhouette_score(z_np, kmeans_labels) if len(np.unique(kmeans_labels)) > 1 else -1
            ward_sc = silhouette_score(z_np, ward_labels) if len(np.unique(ward_labels)) > 1 else -1

            mask = hdbscan_labels != -1
            hdbscan_sc = silhouette_score(z_np[mask], hdbscan_labels[mask]) if len(set(hdbscan_labels) - {-1}) > 1 else -1

            scores = {
                'kmeans': kmeans_sc,
                'ward': ward_sc,
                'hdbscan': hdbscan_sc
            }

            best_cluster_alg = max(scores, key=scores.get)
            print(f"Best clustering algorithm based on silhouette score: {best_cluster_alg}")
            print(f"Silhouette Scores -- KMeans: {kmeans_sc:.4f} | Ward: {ward_sc:.4f} | HDBSCAN: {hdbscan_sc:.4f}")

            n_clusters = (
                len(np.unique(kmeans_labels)) if best_cluster_alg == 'kmeans' else
                len(np.unique(ward_labels)) if best_cluster_alg == 'ward' else
                len(set(hdbscan_labels) - { -1 })  # exclude noise points for HDBSCAN
            )

            if B_t is not None:
                # one hot encoding of batch labels for DEC training
                B_oh = torch.FloatTensor(np.eye(n_batches)[batch_labels]).to(DEVICE)
            else:
                B_oh = None


            dec_label, dec_z, cluster_layer = run_dec_ae(
                model=best_model,
                X_t=X_t,
                B_oh=B_oh,
                n_clusters=n_clusters, # meaningful clusters
                latent_dim=z_np.shape[1],
                gamma=best_model_params['beta'] if 'beta' in best_model_params else 0, # only used for BetaVAE and BatchVAE
                max_iter=200,
                update_interval=10,
                tol=1e-3,
                lr=0.001
            )
        else:
            print(f"{model} model has NO valid clusters (gap statistics for kmeans/ward and validity index for hdbscan) -> Skipping DEC...")
            dec_label = np.array([-1] * z_np.shape[0]) # assign -1 to all samples if no valid clustering labels found

        labels_df[f'{model_lower}_dec'] = dec_label

        print(f"Finished {model} model pipeline. Latent representations and clustering results saved to {results_dir}.")

    return labels_df

def gnn_pipeline(
    models: list, # models part of consensus
    pyg_data,
    batch_labels: np.ndarray,
    labels_df: pd.DataFrame,
    protein_names: list,
    results_dir: str
) -> pd.DataFrame:
    """
    Pipeline for GNN models
    """

    transform = RandomLinkSplit(num_val=0,
                                num_test=0.2,
                                is_undirected=True,
                                add_negative_train_samples=True,
                                split_labels=True)

    train_data, _, test_data = transform(pyg_data)

    print(f"Total edges in full dataset: {pyg_data.edge_index.shape[1]//2}") # since undirected, divide by 2
    print(f"Train: {train_data.keys}")
    print(f"Number of training (+val) edges: {train_data.pos_edge_label_index.size(1)}")
    print(f"Test: {test_data.keys}")
    print(f"Number of positive test edges: {test_data.pos_edge_label_index.size(1)}")
    print(f"Number of negative test edges: {test_data.neg_edge_label_index.size(1)}\n")

    with open(os.path.join(results_dir, "INFO.txt"), "a") as f:
        f.write(f"n samples: {pyg_data.num_nodes} | n features: {pyg_data.num_features}\n")
        f.write(f"Train edges: {train_data.pos_edge_label_index.size(1)} | Test edges: {test_data.pos_edge_label_index.size(1)}\n")
        f.write(f"Device: {DEVICE}\n")
        f.write(f"{'='*100}\n")

    train_fold_splits = get_cv_edge_splits(train_data,
                                           n_folds=5,
                                           show_info=False)

    print(f"Fold sizes: "
          f"train edges: {[f['train_edge_index'].shape[1] for f in train_fold_splits]} | "
          f"pos val edges: {[f['val_pos_edge_index'].shape[1] for f in train_fold_splits]} | "
          f"neg val edges: {[f['val_neg_edge_index'].shape[1] for f in train_fold_splits]}\n")


    vgae_param_grid ={
            'hidden_dims': [[32, 16], [16, 8], [32], [16], [8]],
            'latent_dim': [8, 4], 
            'heads': [1, 2, 4], 
            'dropout': [0.0, 0.2],
            'variational': [True],
            'beta': [0.1, 1.0, 10.0], # weight on KL divergence loss for VGAE, ignored for GAE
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
        "beta": [0.001, 0.01, 0.1, 1, 10, 100],
    }

    arvga_param_grid = {
        'hidden_dims': [[32, 16], [16, 8], [32], [16], [8]],
        'latent_dim': [8, 4],
        'variational': [True, False],
        'heads': [1, 2], # heads*hidden_dim <= in_dim
        'discriminator_hidden_dim': [16, 32],
        'dropout': [0.0, 0.2],
        'lr_encoder': [0.001],
        'lr_discriminator': [0.001]
    }

    results_dir = str(results_dir)

    latent_spaces = {}

    if models == []:
        print(f"No GNN models specified. Skipping GNN pipeline...")
        return labels_df

    if 'vgae' in models:
        # Train VGAE model
        print(f"Running VGAE...")
        vgae_model, vgae_params = run_vgae(train_data=train_data,
                                        train_fold_splits=train_fold_splits,
                                        test_data=test_data,
                                        param_grid=vgae_param_grid,
                                        results_dir=results_dir)

        # save hyperparameters to JSON file
        # vgae_params_path = save_hyperparameters(param_grid=vgae_params,
        #                     model_name="vgae",
        #                     dataset=dataset,
        #                     disease=disease)

        # Get latent space from training on full dataset
        vgae_model = vgae_model.to(DEVICE)
        vgae_model.eval()
        with torch.no_grad():
            vgae_mu, vgae_logstd, full_attn_weights = vgae_model.encode(pyg_data.x, pyg_data.edge_index)
            vgae_z = vgae_model.reparametrize(vgae_mu, vgae_logstd)

        vgae_z_np = vgae_z.cpu().detach().numpy()

        print(f"VGAE latent space dimensions: {vgae_z_np.shape}")
        # Save
        np.save(results_dir + "vgae_z.npy", vgae_z_np)
        torch.save(full_attn_weights, results_dir + "vgae_attn_weights.pt")
        
        print(f"VGAE latent space saved...")
        latent_spaces['vgae'] = vgae_z_np

        kmeans_lab, hdbscan_lab, ward_lab = three_clustering(vgae_z_np, show_info=False)
        labels_df['vgae_kmeans'] = kmeans_lab
        labels_df['vgae_hdbscan'] = hdbscan_lab
        labels_df['vgae_ward'] = ward_lab

        # ig attributions
        print(f"Computing IG attributions for VGAE...")
        vgae_attr_df = compute_ig_attributions_gnn(model=vgae_model,
                                                   X_t=pyg_data.x,
                                                    edge_index=pyg_data.edge_index,
                                                    variational=True,
                                                    n_steps=100,
                                                    protein_names=protein_names)
        vgae_attr_df.to_csv(results_dir + "vgae_ig_attributions.csv", index=False)

        vgae_importance_df = aggregate_protein_importance(vgae_attr_df, method='l2')
        vgae_importance_df.to_csv(results_dir + "vgae_protein_importance.csv", index=False)
        print(f"VGAE protein importance saved...")

        # permutation test for attention weights
        print(f"Running permutation test for VGAE attention weights...")
        perm_test_results = permutation_test_attention(edge_index=pyg_data.edge_index,
                                                       attn_weights=full_attn_weights,
                                                       batch_labels=batch_labels,
                                                         n_permutations=1000)
        observed, mean_perm_score, p_value = perm_test_results
        print(f"Observed attention score: {observed:.4f}")
        print(f"Mean permuted attention score: {mean_perm_score:.4f}")
        print(f"P-value: {p_value:.4f}")

        # for each cluster label analyse attention
        results_dir_attention = os.path.join(results_dir, "vgae_attention_analysis")
        os.makedirs(results_dir_attention, exist_ok=True)
        names = ["kmeans", "hdbscan", "ward"]
        for name, cluster_label in zip(names, [kmeans_lab, hdbscan_lab, ward_lab]):
            path = os.path.join(results_dir_attention, f"{name}.csv")
            print(f"Analysing attention for {name} clustering...")
            cluster_analysis_results = analyse_attention(edge_index=pyg_data.edge_index,
                                                         attn_weights=full_attn_weights,
                                                         cluster_labels=cluster_label,
                                                         batch_labels=batch_labels,
                                                         save_path=path)

    if 'arvga' in models:
        # Train arvga
        print(f"\n\nRunning ARVGA...")
        arvga_model, arvga_params = run_arvga(train_data = train_data,
                train_fold_splits = train_fold_splits,
                test_data = test_data,
                param_grid=arvga_param_grid,
                results_dir=results_dir)
        
        # save hyperparameters to JSON file
        # arvga_params_path = save_hyperparameters(param_grid=arvga_params,
        #                     model_name="arvga",
        #                     dataset=dataset,
        #                     disease=disease)

        # Compute full set
        arvga_model = arvga_model.to(DEVICE)
        arvga_model.eval()
        with torch.no_grad():
            arvga_z = arvga_model.encode(pyg_data.x, pyg_data.edge_index)

        arvga_z_np = arvga_z.cpu().detach().numpy()
        print(f"ARVGA latent space shape: {arvga_z_np.shape}")

        # Save
        np.save(results_dir + "arvga_z.npy", arvga_z_np)
        print(f"ARVGA latent space saved...")
        latent_spaces['arvga'] = arvga_z_np

        # ig attributions
        print(f"Computing IG attributions for ARVGA...")
        arvga_attr_df = compute_ig_attributions_gnn(model=arvga_model,
                                                    X_t=pyg_data.x,
                                                    edge_index=pyg_data.edge_index,
                                                    variational=True,
                                                    n_steps=100,
                                                    protein_names=protein_names)
        arvga_attr_df.to_csv(results_dir + "arvga_ig_attributions.csv", index=False)

        arvga_importance_df = aggregate_protein_importance(arvga_attr_df, method='l2')
        arvga_importance_df.to_csv(results_dir + "arvga_protein_importance.csv", index=False)
        print(f"ARVGA protein importance saved...")

    
    if 'daegc' in models:
        # Train DAEGC model
        print(f"\n\nRunning DAEGC...")
        daegc_model, daegc_params = run_daegc(train_data=train_data,
                                            train_fold_splits = train_fold_splits,
                                            test_data = test_data,
                param_grid=daegc_param_grid,
                results_dir = results_dir)
        
        # daegc_params_path = save_hyperparameters(param_grid=daegc_params,
        #                     model_name="daegc",
        #                     dataset=dataset,
        #                     disease=disease)

        daegc_model = daegc_model.to(DEVICE)
        # initalise labels and fine tune model again on full dataset
        daegc_initial = initialize_centroids(daegc_model,
                                            data=pyg_data,
                                            n_clusters = daegc_params['n_clusters'])
        daegc_model = finetune(
            model = daegc_model,
            data = pyg_data,
            initial_labels = daegc_initial,
            epochs = 150,
            lr = daegc_params['finetune_lr'],
            beta = daegc_params['beta'],
            update_interval = 10,
            convergence_delta = 0.001,
            patience = 20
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
        print(f"SC: {daegc_metrics['sc']:.4f} | CHI: {daegc_metrics['chi']:.4f} | DBI: {daegc_metrics['dbi']:.4f}")

        
        labels_df['daegc'] = daegc_labels
        print(f"DAEGC completed successfully.")
    

    return labels_df


def joint_pipeline(
    models: list, # models part of consensus
    batch_corrected_features: np.ndarray,
    uncorrected_features: np.ndarray,
    batch_labels: np.ndarray,
    protein_names: list,
    labels_df: pd.DataFrame,
    results_dir: str
):
    gnn_models = {'VGAE', 'ARVGA', 'DAEGC'}.union({'vgae', 'arvga', 'daegc'})
    ae_models = {'AE', 'DAE', 'VAE', 'BetaVAE', 'BatchVAE'}.union({'ae', 'dae', 'vae', 'betavae', 'batchvae'})

    bc_loaders, u_loaders, n_batches, in_dim = get_data_loaders(
        batch_corrected_features=batch_corrected_features,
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
    adj = create_graph(data=batch_corrected_features, k=k, metric=knn_metric, normalise=normalise, self_loops=self_loops)
    print(f"Graph adjacency matrix shape: {adj.shape}")

    pyg_data = to_pyg_data(adj, features=batch_corrected_features)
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


    for model in models:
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
                X_t = torch.tensor(batch_corrected_features, dtype=torch.float32).to(DEVICE)
                B_t = None

            z_np = get_latent_space(best_model, X_t, B_t)  # returns np.ndarray of latent representations

        elif model in gnn_models:
            best_model_params, best_score = tune_hyperparameters_gnn(
                model_type=model,
                data =train_data,
                fold_splits=train_fold_splits,
                in_dim=pyg_data.num_features,
                n_trials = 100,
                n_splits=5,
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
                beta=best_model_params['beta']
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
            attr_df = compute_ig_contributions(best_model, model, X_t, B_t, protein_names=protein_names)
        elif model in gnn_models:
            attr_df = compute_ig_attributions_gnn(model=best_model,
                                                    X_t=pyg_data.x,
                                                    edge_index=pyg_data.edge_index,
                                                    variational=True,
                                                    n_steps=100,
                                                    protein_names=protein_names)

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

    return labels_df