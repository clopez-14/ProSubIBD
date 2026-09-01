from ibd.config import SEED, set_seed, PROJECT_ROOT

import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected, to_scipy_sparse_matrix

import pandas as pd
import numpy as np

# metrics for intrinsic evaluation
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.metrics.pairwise import cosine_similarity

import os
import json

set_seed()

# creating graphs
def create_graph(data: pd.DataFrame, k=5, metric='pearson', normalise=False, self_loops=False) -> np.ndarray:
    """
    Create a k-nearest neighbor graph from the data.
    
    Parameters
    ----------
        data (pd.DataFrame): Input data: samples x features
        k (int): Number of nearest neighbors.
        metric (str): Distance metric to use ('pearson' or 'spearman').
        normalise (bool): Whether to normalise the adjacency matrix.
        self_loops (bool): Whether to include self-loops.
    
    Returns
    -------
        np.ndarray: Adjacency matrix of the k-nearest neighbor graph.
    """

    print(f"Creating graph with k={k}, metric={metric}, normalise={normalise}, self_loops={self_loops}...")

    distances = None

    if metric == 'pearson':
        # Compute Pearson correlation matrix
        p_corrs = np.corrcoef(data) # compute correlation between samples (rows)

        # edges are based on positive correlations, so negative correlation are set furthers away
        distances = 1 - p_corrs 

    elif metric == 'cosine':
        # Compute cosine similarity matrix
        cos_sims = cosine_similarity(data)
        distances = 1 - cos_sims  # Convert similarity to distance
        
    elif metric == 'spearman':
        # Compute Spearman correlation
        raise NotImplementedError("Spearman correlation is not implemented yet.")
    else:
        raise ValueError("Unsupported metric. Use 'pearson', 'cosine', or 'spearman'.")
    
    # Create k-nearest neighbor graph
    adj = np.zeros(distances.shape)
    for i in range(distances.shape[0]):
        sorted_indices = np.argsort(distances[i])
        knn_indices = sorted_indices[sorted_indices != i][:k]  # Get indices of k nearest neighbors (excluding self)
        adj[i, knn_indices] = 1  # Set edges to 1

    # ensure symmetry for undirected graph 
    adj = np.maximum(adj, adj.T)

    if normalise:
        adj = normalise_adjacency(adj)
    if not self_loops:
        np.fill_diagonal(adj, 0)

    return adj

def save_graph(adj, pyg_data, subject_ids, feature_source, save_dir):
    """
    Save the PyG data object, adjacency matrix, and subject IDs """

    # Save PyG data object
    torch.save(pyg_data, os.path.join(save_dir, f"pyg_data_{feature_source}.pt"))
    
    # Save adjacency matrix
    np.save(os.path.join(save_dir, f"adjacency_matrix_{feature_source}.npy"), adj)
    
    # Save subject IDs
    with open(os.path.join(save_dir, f"subject_ids_{feature_source}.json"), 'w') as f:
        json.dump(subject_ids, f, cls=NumpyEncoder)

def normalise_adjacency(adj: np.ndarray) -> np.ndarray:
    """
    Normalise the adjacency matrix using symmetric normalisation: D^(-1/2) * A * D^(-1/2)
    
    Parameters:
    adj (np.ndarray): Adjacency matrix to normalise.
    
    Returns:
    np.ndarray: Normalised adjacency matrix.
    """
    degree = np.sum(adj, axis=1)
    degree_inv_sqrt = np.where(degree > 0, 1.0 / np.sqrt(degree), 0.0) # Handle zero degree
    D_inv_sqrt = np.diag(degree_inv_sqrt)
    return D_inv_sqrt @ adj @ D_inv_sqrt


# Compute intrinsic metrics for clustering evaluation
def intrinsic_metrics(data: pd.DataFrame, cluster_labels: list) -> dict:
    """
    Compute intrinsic metrics for clustering evaluation: silhouette score, calinski-harabasz score, davies-bouldin score.

    Parameters:
    data (pd.DataFrame): Input data: samples x features
    cluster_labels (list): Cluster labels for each sample.

    Returns:
    dict: Dictionary containing the computed metrics. Keys are 'sc', 'chi', 'dbi'.
    """
    metrics = {}

    # Compute silhouette score
    metrics['sc'] = round(silhouette_score(data, cluster_labels), 4)
    # Compute calinski-harabasz score
    metrics['chi'] = round(calinski_harabasz_score(data, cluster_labels), 4)
    # Compute davies-bouldin score
    metrics['dbi'] = round(davies_bouldin_score(data, cluster_labels), 4)

    return metrics

def to_pyg_data(adj: np.ndarray, features: pd.DataFrame) -> Data:
    """
    Convert adjacency matrix and feature dataframe to PyTorch Geometric Data object.
    
    Parameters:
    adj (np.ndarray): Adjacency matrix of the graph.
    features (pd.DataFrame): Feature dataframe (samples x features).
    
    Returns:
    Data: PyTorch Geometric Data object containing edge_index and x.

    Edge weights are not used in this implementation, but can be added as needed.
    """
    # Convert adjacency matrix to edge_index format
    # shape of edge_index is [2, num_edges]
    edge_index = torch.tensor(np.array(np.nonzero(adj)), dtype=torch.long)
    
    # Convert features to tensor
    x = torch.tensor(features, dtype=torch.float) 
    num_nodes = adj.shape[0]
    num_features = features.shape[1]

    # compute M for 2-hop adjacency matrix - used by DAEGC

    # Compute 2-hop adjacency matrix M
    sparse_adj = to_scipy_sparse_matrix(edge_index, num_nodes=num_nodes)

    sparse_adj2 = sparse_adj @ sparse_adj  # A^2
    coo_A2 = sparse_adj2.tocoo()  # Convert to COO 

    # Convert back to edge_index 
    edge_index_M = torch.tensor(np.vstack((coo_A2.row, coo_A2.col)), dtype=torch.long)
    edge_index_M = to_undirected(edge_index_M)  # Ensure undirected edges

    return Data(x=x, edge_index=edge_index, edge_index_M=edge_index_M, num_nodes = num_nodes, num_features = num_features)  # Return both edge_index and edge_index_M

def get_latest_run_dir(dataset: str, disease: str) -> str:
    results_dir = PROJECT_ROOT / "outputs" / "model_results" / f"{dataset}_{disease}"
    if not os.path.exists(results_dir):
        raise FileNotFoundError(f"Results directory for {dataset} and {disease} does not exist: {results_dir}")

    # subdirectories are timestamps in the format yyyymmdd-HHMM
    latest_dirs = sorted([d for d in os.listdir(results_dir) if os.path.isdir(results_dir / d)])
    if not latest_dirs:
        raise FileNotFoundError(f"No run directories found for {dataset} and {disease} in {results_dir}")

    latest_dir = latest_dirs[-1]  # get the latest directory
    return results_dir / latest_dir

def is_reproducible():
    """
    Check reproducibility of model outputs by comparing the latest two runs for each disease and model.
    """
    results_dir = PROJECT_ROOT / "outputs" / "model_results"
    checked_diseases = set()
    for disease in ["CD", "UC"]:
        dir = results_dir / f"ibdome_{disease}"

        # latest 2 directrories - directoryes are timestamps yyyymmdd-HHMM
        latest_dirs = sorted([d for d in os.listdir(dir) if os.path.isdir(dir / d)])

        # check if there are at least 2 directories to compare
        if len(latest_dirs) < 2:
            print(f"Not enough directories to compare for disease {disease}. Skipping...")

        checked_diseases.add(disease)

        latest_dirs = latest_dirs[-2:] # get the latest 2 directories
        dir1 = dir / latest_dirs[0]
        dir2 = dir / latest_dirs[1]

        print(f"Comparing directories for disease {disease}:")
        print(f"Directory 1: {dir1}")
        print(f"Directory 2: {dir2}")

        dir1_zs = {}
        dir2_zs = {}
        dir1_labels_df = None
        dir2_labels_df = None
        for dir in [dir1, dir2]:
            for file in os.listdir(dir):
                if file.endswith("z.npy"):
                    model_name = file.split("_")[0]
                    zs = np.load(dir / file)
                    if dir == dir1:
                        dir1_zs[model_name] = zs
                    else:
                        dir2_zs[model_name] = zs

                if file == 'model_labels.csv':
                    labels = pd.read_csv(dir / file)
                    if dir == dir1:
                        dir1_labels_df = labels
                    else:
                        dir2_labels_df = labels

        # check keys are the same
        if not set(dir1_zs.keys()) == set(dir2_zs.keys()):
            raise ValueError("Model names do not match between directories")

        for model_name in dir1_zs.keys():
            zs1 = dir1_zs[model_name]
            zs2 = dir2_zs[model_name]

            # check shapes are the same
            if not zs1.shape == zs2.shape:
                raise ValueError(f"Shapes do not match for model {model_name}: {zs1.shape} vs {zs2.shape}")

            # check values are exactly the same
            if not np.array_equal(zs1, zs2):
                raise ValueError(f"Values do not match for model {model_name} in disease {disease}")

        # check labels are the same
        if dir1_labels_df is not None and dir2_labels_df is not None:
            if not dir1_labels_df.equals(dir2_labels_df):
                raise ValueError(f"Model labels do not match between directories for disease {disease}")
        elif dir1_labels_df is None and dir2_labels_df is None:
            pass
        else:
            raise ValueError("One directory has labels and the other does not")

        # check if the directories are identical
        dir1_files = set(os.listdir(dir1))
        dir2_files = set(os.listdir(dir2))
        if dir1_files != dir2_files:
            raise ValueError(f"Files do not match between directories for disease {disease}:\n{dir1_files} vs {dir2_files}")

        # for each file with the same name, check if the contents are the same
        for file in dir1_files.intersection(dir2_files):
            file1_path = dir1 / file
            file2_path = dir2 / file

            if os.path.isfile(file1_path) and os.path.isfile(file2_path):
                if not os.path.samefile(file1_path, file2_path):
                    with open(file1_path, 'rb') as f1, open(file2_path, 'rb') as f2:
                        if f1.read() != f2.read():
                            raise ValueError(f"File contents do not match for {file} in disease {disease}")

    if checked_diseases == {"CD", "UC"}:
        print(f"Reproducibility check passed for diseases: {', '.join(checked_diseases)}")

    elif checked_diseases == {"CD"}:
        print(f"Reproducibility check passed for disease: CD. No results found for UC.")

    elif checked_diseases == {"UC"}:
        print(f"Reproducibility check passed for disease: UC. No results found for CD.")
        
    else:
        print(f"No results found for either disease. Reproducibility check skipped.")

class NumpyEncoder(json.JSONEncoder):
    """ Custom encoder for numpy data types """
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.bool_, np.bool)):
            return bool(obj)
        return super().default(obj)