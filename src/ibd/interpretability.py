from ibd.config import SEED
from ibd.models import ProtVGAE, ARVGA, ARGA

import torch
import numpy as np
import pandas as pd

from captum.attr import IntegratedGradients

import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from matplotlib.lines import Line2D

MAX_N_STEPS = 800 # retry 4 times from 50 -> 100 -> 200 -> 400 -> 800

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
            mu, _ = model.encode(x)
            return mu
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

    completeness = False  # flag to check completeness of IG attributions
    while not completeness:
        model.eval()
        latent_fn, requires_batch = get_latent_fn(model, model_type)
        ig = IntegratedGradients(latent_fn)

        if requires_batch and B_t is None:
            raise ValueError("Batch information (B_t) is required for BatchVAE.")

        with torch.no_grad():
            n_latent = (latent_fn(X_t, B_t) if requires_batch else latent_fn(X_t)).shape[1]
            f_baseline_all = (latent_fn(torch.zeros_like(X_t), B_t) if requires_batch else latent_fn(torch.zeros_like(X_t)))
            f_input_all = (latent_fn(X_t, B_t) if requires_batch else latent_fn(X_t))

        baseline = torch.zeros_like(X_t)  # baseline is a zero tensor of the same shape as input
        attributions = torch.zeros((n_latent, X_t.shape[1]))  # initialize attribution matrix
        max_relative_gap = 0.0  # to track the maximum relative gap for completeness check
        worst_dim = None  # to track the dimension with the worst convergence delta
        
        for dim in range(n_latent):
            kwargs = dict(inputs=X_t, baselines=baseline, target=dim, 
                        n_steps=n_steps, return_convergence_delta=True)

            if requires_batch:
                kwargs['additional_forward_args'] = (B_t,)
            
            attr, delta = ig.attribute(**kwargs)
            attributions[dim] = attr.abs().mean(dim=0)  # average over samples

            # aggregate relative gap -- sum across the batch, not per-sample max delta
            output_diff = (f_input_all[:, dim] - f_baseline_all[:, dim]).abs().sum().item()
            total_delta = delta.abs().sum().item()
            relative_gap = total_delta / (output_diff + 1e-8)  # avoid division by zero

            if relative_gap > max_relative_gap:
                max_relative_gap = relative_gap
                worst_dim = dim
                print(f"Warning: High completeness gap ({relative_gap:.4f}) for latent dimension {dim}.")

        # completeness check: ensure that the sum of attributions approximates the change in output (delta)
        if max_relative_gap > 0.01:
            if n_steps >= MAX_N_STEPS:
                print(f"Warning: Completeness may be unreliable after maximum number of steps ({MAX_N_STEPS}) reached. Stopping.")
                completeness = True  # exit the loop even if completeness is not satisfied
            else:
                n_steps *= 2  # double the number of steps for better approximation
                print(f"Increasing n_steps to {n_steps} and recomputing IG attributions.")
        else:
            completeness = True  # all dimensions passed the completeness check

    names = protein_names or [f"p_{i}" for i in range(X_t.shape[1])]

    attr_df = pd.DataFrame(attributions.numpy().T, columns=[f"z_{i}" for i in range(n_latent)])
    attr_df.insert(0, "protein", names) # first column is the protein names, rest are latent dimensions

    df = aggregate_protein_importance(attr_df)  # sort by aggregated importance (l2 norm) in descending order

    return attr_df


def get_latent_fn_gnn(model):
    """
    Returns a callable function that computes the latent representation of the input data
    for GNN models.

    Parameters
    ----------
        model: torch.nn.Module
            The trained GNN model.
        variational: bool
            Whether the model is variational (e.g., VGAE).

    Returns
    -------
        callable:
            A function that computes the latent representation given input features and edge information.
    """
    if isinstance(model, ProtVGAE):
        def fn(x, edge_index):
            mu, logstd, attn_weights = model.encode(x, edge_index)
            return mu
        return fn

    elif isinstance(model, ARVGA):
        def fn(x, edge_index):
            mu, logstd = model.encode(x, edge_index)
            return mu
        return fn

    elif isinstance(model, ARGA):
        def fn(x, edge_index):
            z = model.encode(x, edge_index)
            return z
        return fn

    else:
        raise ValueError(f"Invalid model type: {type(model)}. Choose from 'VGAE', 'ARVGA', 'ARGA'.")
    

def compute_ig_attributions_gnn(model, X_t, edge_index, variational=True, 
                                n_steps=50, protein_names=None):
    """
    Computes the Integrated Gradients (IG) contributions for a GNN model.

    Protein -> latent-dim attribution matrix

    Parameters
    ----------
        model: torch.nn.Module
            The trained GNN model.
        X_t: torch.Tensor
            Input tensor for which to compute IG contributions.
        edge_index: torch.Tensor
            Edge indices for the graph.
        edge_weight: torch.Tensor, optional
            Edge weights for the graph.
        variational: bool
            Whether the model is variational (e.g., VGAE).
        n_steps: int
            Number of steps for the IG approximation.
        protein_names: list, optional
            List of protein names corresponding to the input features.
    
    Returns
    -------
        pd.DataFrame:
            DataFrame containing IG contributions with proteins as rows and latent dimensions as columns.
    """
    completeness = False  # flag to check completeness of IG attributions
    while not completeness:
        model.eval()
        fn = get_latent_fn_gnn(model)
        n_nodes = X_t.shape[0]

        with torch.no_grad():
            n_latent = fn(X_t, edge_index).shape[1]
            
        ig = IntegratedGradients(fn)

        baseline = torch.zeros_like(X_t)  # baseline is a zero tensor of the same shape as input

        attributions = torch.zeros((n_latent, X_t.shape[1]))  # initialize attribution matrix

        max_relative_gap = 0.0  # to track the maximum relative gap for completeness check
        worst_dim = None  # to track the dimension with the worst convergence delta
        for dim in range(n_latent):
            attr = ig.attribute(
                inputs=X_t, baselines=baseline, target=dim, n_steps=n_steps,
                additional_forward_args=(edge_index,),
                internal_batch_size=n_nodes  # process all nodes at once
            )
            attributions[dim] = attr.abs().mean(dim=0)  # average over nodes


            # correct GNN-appropriate validation: aggregate completeness, not per-row delta
            with torch.no_grad():
                f_input = fn(X_t, edge_index)[:, dim].sum()
                f_baseline = fn(baseline, edge_index)[:, dim].sum()
            output_diff = abs(f_input - f_baseline).item() + 1e-8  # avoid division by zero
            gap = (attr.sum() - (f_input - f_baseline)).abs().item()
            relative_gap = gap / output_diff

            if relative_gap > max_relative_gap:
                print(f"Warning: High completeness gap ({relative_gap:.4f}) for latent dimension {dim}.")
                if relative_gap > max_relative_gap:
                    max_relative_gap = relative_gap
                    worst_dim = dim

        if max_relative_gap > 0.01:
            if n_steps >= MAX_N_STEPS:
                print(f"Warning: Completeness may be unreliable after maximum number of steps ({MAX_N_STEPS}) reached. Stopping.")
                completeness = True  # exit the loop even if completeness is not satisfied
            else:
                n_steps *= 2  # double the number of steps for better approximation
                print(f"Increasing n_steps to {n_steps} and recomputing IG attributions.")
        else:
            completeness = True  # all dimensions passed the completeness check

    names = protein_names or [f"p_{i}" for i in range(X_t.shape[1])]
    df = pd.DataFrame(attributions.numpy().T, columns=[f"z_{i}" for i in range(n_latent)])
    df.insert(0, "protein", names)

    df = aggregate_protein_importance(df)  # sort by aggregated importance (l2 norm) in descending order

    return df

def aggregate_protein_importance(attr_df):
    """
    Aggregates protein importance scores across latent dimensions used in computing IG contributions.

    Parameters
    ----------
        attr_df: pd.DataFrame
            DataFrame containing IG contributions with proteins as rows and latent dimensions as columns.
        method: str
            Method for aggregation ('l2' for L2 norm, 'mean' for mean absolute value).

    Returns
    -------
        pd.DataFrame:
            Attribution df with aggregated protein importance scores.
    """
    z_cols = [col for col in attr_df.columns if col != "protein"]
    values = attr_df[z_cols].values

    attr_df["importance_l2"] = np.linalg.norm(values, axis=1)
    attr_df["importance_abs_mean"] = np.mean(np.abs(values), axis=1)

    attr_df = attr_df.sort_values(by="importance_l2", ascending=False).reset_index(drop=True)


    return attr_df

def analyse_attention():
    pass

def permutation_test_attention():
    pass

def plot_attention_network():
    pass