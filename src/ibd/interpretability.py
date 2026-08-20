import torch
import numpy as np
import pandas as pd
from captum.attr import IntegratedGradients

def get_latent_fn(model, model_type):
    """
    Returns a callable function that computes the latent representation of the input data
    based on the model type.
    """
    if model_type == 'BatchVAE':
        def fn(x, batch_onehot):
            mu, _ = model.encode(x, batch_onehot)
            return mu
        return fn, True

    elif model_type in ['VAE', 'BetaVAE']:
        def fn(x):
            h = model.encode(x)
            return model.fc_mu(h)
        return fn, False

    else:
        def fn(x):
            return model.encode(x) # for AE and DAE, encode returns the latent representation directly
        return fn, False


def compute_ig_contributions(model, model_type, X_t, B_t=None, n_steps=50, protein_names=None):
    """
    Computes the Integrated Gradients (IG) contributions for the input data.

    Protein -> latent-dim attribution matrix

    Parameters
    ----------
        model: torch.nn.Module
            The trained model.
        model_type: str
            Type of the model ('AE', 'DAE', 'VAE', 'BetaVAE', 'BatchVAE').
        X_t: torch.Tensor
            Input tensor for which to compute IG contributions.
        B_t: torch.Tensor, optional
            Batch information tensor (required for BatchVAE).
        n_steps: int
            Number of steps for the IG approximation.
        protein_names: list, optional
            List of protein names corresponding to the input features.

    Returns
    -------
        np.ndarray:
            IG contributions as a numpy array.
    """
    model.eval()
    latent_fn, requires_batch = get_latent_fn(model, model_type)
    ig = IntegratedGradients(latent_fn)

    if requires_batch and B_t is None:
        raise ValueError("Batch information (B_t) is required for BatchVAE.")

    with torch.no_grad():
        n_latent = (latent_fn(X_t, B_t) if requires_batch else latent_fn(X_t)).shape[1]

    baseline = torch.zeros_like(X_t)  # baseline is a zero tensor of the same shape as input
    attributions = torch.zeros((n_latent, X_t.shape[1]))  # initialize attribution matrix
    max_delta = 0.0  # to track the maximum convergence delta

    for dim in range(n_latent):
        kwargs = dict(inputs=X_t, baselines=baseline, target=dim, 
                      n_steps=n_steps, return_convergence_delta=True)

        if requires_batch:
            kwargs['additional_forward_args'] = (B_t,)
        
        attr, delta = ig.attribute(**kwargs)
        attributions[dim] = attr.abs().mean(dim=0)  # average over samples
        max_delta = max(max_delta, delta.abs().max().item())

    if max_delta > 0.05:
        print(f"Warning: High convergence delta ({max_delta:.4f}) for latent dimension {dim}. Consider increasing n_steps.")

    names = protein_names or [f"Protein_{i}" for i in range(X_t.shape[1])]

    return pd.DataFrame(attributions.numpy().T, index=names, columns=[f"z_{i}" for i in range(n_latent)])


def aggregate_protein_importance(attr_df, method="l2"):
    """
    Aggregates protein importance scores across latent dimensions.

    Parameters
    ----------
        attr_df: pd.DataFrame
            DataFrame containing IG contributions with proteins as rows and latent dimensions as columns.
        method: str
            Method for aggregation ('l2' for L2 norm, 'mean' for mean absolute value).

    Returns
    -------
        pd.Series:
            Aggregated protein importance scores.
    """
    if method == "l2":
        return pd.Series(np.linalg.norm(attr_df.values, axis=1), index=attr_df.index)
    elif method == "max":
        return attr_df.max(axis=1)
    else:
        raise ValueError("Invalid aggregation method. Choose 'l2' or 'max'.")