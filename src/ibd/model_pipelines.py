from ibd.config import PROJECT_ROOT, set_seed, DEVICE, SEED

import torch
from torch.utils.data import DataLoader, TensorDataset
from torch_geometric.transforms import RandomLinkSplit

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, KFold
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


# from ibd.dec import run_dec_ae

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

# make data loaders with uncorrected features only for datasets that don't require batch correction
def data_loaders(features: np.ndarray):
    """
    Function to create data loaders for datasets that don't require batch correction.

    Parameters
    ----------
        features (np.ndarray):
            Feature matrix.
    
    Returns
    -------
        train_dl (DataLoader):
            DataLoader for training set.

        val_dl (DataLoader):
            DataLoader for validation set.

        test_dl (DataLoader):
            DataLoader for test set.

    """
    X_t = torch.tensor(features, dtype=torch.float32).to(DEVICE)
    n_samples = X_t.shape[0]

    # 20% for testing
    indices = np.arange(n_samples)
    trainval_idx, test_idx = train_test_split(indices,
                                        test_size=0.2,
                                        random_state=SEED)

    X_test = X_t[test_idx]
    X_trainval = X_t[trainval_idx]

    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)

    fold_loaders = []

    # set B_t to be a placeholder tensor of zeros since we don't have batch labels for datasets that don't require batch correction
    B_t = torch.zeros((n_samples, 1)).to(DEVICE)

    for fold, (train_idx, val_idx) in enumerate(kf.split(X_trainval)):
        train_ds = TensorDataset(X_trainval[train_idx], B_t[trainval_idx][train_idx])
        val_ds = TensorDataset(X_trainval[val_idx], B_t[trainval_idx][val_idx]) 
        train_dl = make_data_loader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
        val_dl = make_data_loader(val_ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)

        fold_loaders.append((train_dl, val_dl))

    # test loader
    test_ds = TensorDataset(X_test, B_t[test_idx])
    test_dl = make_data_loader(test_ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=False)


    # trainval loader for refitting the final model
    trainval_ds = TensorDataset(X_trainval, B_t[trainval_idx])
    trainval_dl = make_data_loader(trainval_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    return fold_loaders, test_dl, trainval_dl, X_t.shape[1]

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

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED) # since we are stratifying by batch labels, we can use StratifiedKFold to ensure that each fold has a similar distribution of batches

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
