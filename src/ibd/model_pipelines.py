from ibd.config import DEVICE

import torch
from torch.utils.data import DataLoader, TensorDataset
from torch_geometric.transforms import RandomLinkSplit

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, KFold
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


import numpy as np


from typing import NamedTuple


def make_data_loader(dataset: TensorDataset, batch_size: int, shuffle: bool, drop_last: bool, seed: int) -> DataLoader:
    """
    Function to create a data loader for a given dataset.
    """
    generator = torch.Generator().manual_seed(seed)

    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, 
                      drop_last=drop_last, generator=generator)


class LoaderSet(NamedTuple):
    """
    Named tuple to hold data loaders for training, validation, and testing.
    """
    folds: list # [(train_loader, val_loader), ...] for cross-validation
    test: DataLoader # for final testing of model on held-out test set
    trainval: DataLoader # for final refituning of model on train+val before testing
    scaler: tuple # (mean, std) of train+val only - for full dataset scaling

def fit_scaler(X, ddof=0):
    """
    Function to fit a StandardScaler to the data.

    Parameters
    ----------
        X (np.ndarray):
            Input data to fit the scaler

        ddof (int):
            Delta Degrees of Freedom for standard deviation calculation. Default is 0
    
    Returns
    -------
        mean (np.ndarray):
            Mean of the features.
        std (np.ndarray):
            Standard deviation of the features
    
    """
    mean, std = X.mean(axis=0), X.std(axis=0, ddof=ddof)
    return mean, np.where(std == 0, 1, std)  # Avoid division by zero

def apply_scaler(X, mean, std):
    """
    Function to apply a fitted StandardScaler to the data.

    Parameters
    ----------
        X (np.ndarray):
            Input data to scale.
        mean (np.ndarray):
            Mean of the features from the fitted scaler.
        std (np.ndarray):
            Standard deviation of the features from the fitted scaler.

    Returns
    -------
        X_scaled (np.ndarray):
            Scaled data.
    
    """
    return (X - mean) / std

def to_loader(X, B, batch_size, shuffle, drop_last, seed):
    """
    Function to convert numpy arrays to a PyTorch DataLoader.

    Parameters
    ----------
        X (np.ndarray):
            Input data.
        B (np.ndarray):
            Input labels.

    Returns
    -------
        loader (DataLoader):
            PyTorch DataLoader.

    """
    ds = TensorDataset(torch.tensor(X, dtype=torch.float32, device=DEVICE), 
                       torch.tensor(B, dtype=torch.float32, device=DEVICE))
    
    return make_data_loader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last, seed=seed)

def build_loader(X, B, trainval_idx, test_idx, folds, batch_size, seed):
    """
    Function to build a data loader for the given data and labels.

    Parameters
    ----------
        X (np.ndarray):
            Input data.
        B (np.ndarray):
            Input labels.
        trainval_idx (np.ndarray):
            Indices for the training and validation sets.
        test_idx (np.ndarray):
            Indices for the test set.
        folds (int):
            Number of cross-validation folds.
        batch_size (int):
            Batch size for the data loader.

    Returns
    -------
        data_loaders (DataLoaders):
            Named tuple containing the data loaders for each set.

    """
    # Split the data into training/validation and test sets
    X_tv, B_tv = X[trainval_idx], B[trainval_idx]

    fold_loaders = []
    for tr, val in folds:
        scaler = fit_scaler(X_tv[tr])
        X_tr_scaled = apply_scaler(X_tv[tr], *scaler)
        X_val_scaled = apply_scaler(X_tv[val], *scaler)

        fold_loaders.append((
            to_loader(X_tr_scaled, B_tv[tr], batch_size=batch_size, shuffle=True, drop_last=True, seed=seed),
            to_loader(X_val_scaled, B_tv[val], batch_size=batch_size, shuffle=False, drop_last=False, seed=seed),
        ))

    scaler = fit_scaler(X_tv)
    X_trainval_scaled = apply_scaler(X_tv, *scaler)
    X_test_scaled = apply_scaler(X[test_idx], *scaler)
    # Create the data loaders
    trainval_loader = to_loader(X_trainval_scaled, B_tv, batch_size=batch_size, shuffle=True, drop_last=True, seed=seed)
    test_loader = to_loader(X_test_scaled, B[test_idx], batch_size=batch_size, shuffle=False, drop_last=False, seed=seed)

    print(f"Train+Val loader length: {len(trainval_loader.dataset)}, Test loader length: {len(test_loader.dataset)}")

    return LoaderSet(folds=fold_loaders, test=test_loader, trainval=trainval_loader, scaler=scaler)

def get_data_loaders(feature_sets: dict, batch_labels: np.ndarray, batch_size: int, seed: int):
    """
    Function to get data loaders for the given feature sets and batch labels.

    Parameters
    ----------
        feature_sets (dict):
            Dictionary containing the feature sets.
        batch_labels (np.ndarray):
            Batch labels corresponding to the samples.


    """

    n_samples = len(next(iter(feature_sets.values())))

    assert all(len(v) == n_samples for v in feature_sets.values()), "All feature sets must have the same number of samples."

    if batch_labels is None:
        n_batches, B = 1, np.zeros((n_samples,1), dtype=np.float32) # placeholder for batch labels

    else:
        n_batches = len(np.unique(batch_labels))
        batch_labels = np.asarray(batch_labels)

        B = np.eye(n_batches, dtype=np.float32)[batch_labels]

    # one split, shared by every feature set
    trainval_idx, test_idx = train_test_split(np.arange(n_samples), test_size=0.2, 
                                              random_state=seed, stratify=batch_labels)

    if batch_labels is None:
        print(f"Using KFold - no batch labels provided.")
    else:
        print(f"Using StratifiedKFold - batch labels provided with {n_batches} unique batches.")

    splitter = (KFold if batch_labels is None else StratifiedKFold)(n_splits=5, shuffle=True, random_state=seed)
    strat_key = None if batch_labels is None else batch_labels[trainval_idx]

    folds = list(splitter.split(trainval_idx, strat_key))

    loaders = {
        name: build_loader(np.asarray(X, dtype=np.float32), B, trainval_idx, test_idx, folds=folds, batch_size=batch_size, seed=seed)
        for name, X in feature_sets.items()
    }

    in_dims = set(X.shape[1] for X in feature_sets.values())

    assert len(in_dims) == 1, "All feature sets must have the same number of features."

    return loaders, n_batches, in_dims.pop()


def batch_leaking_test(z_np: np.ndarray, batch_labels: np.ndarray, seed: int):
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
    z_train, z_test, b_train, b_test = train_test_split(z_np, batch_labels, test_size=0.2, random_state=seed, stratify=batch_labels)

    print(f"Logistic Regression:")
    lr = LogisticRegression(max_iter=1000, random_state=seed)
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
    rf = RandomForestClassifier(n_estimators=100, random_state=seed)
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
