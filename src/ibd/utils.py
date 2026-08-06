import pandas as pd
import numpy as np
# metrics for intrinsic evaluation
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.metrics.pairwise import cosine_similarity

from ibd.config import SEED, set_seed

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
    dict: Dictionary containing the computed metrics. Keys are 'silhouette_score', 'calinski_harabasz_score', 'davies_bouldin_score'.
    """
    metrics = {}

    # print("Calculating following intrinsic metrics: silhouette score, calinski-harabasz score, davies-bouldin score")

    metrics['silhouette_score'] = round(silhouette_score(data, cluster_labels), 4)
    metrics['calinski_harabasz_score'] = round(calinski_harabasz_score(data, cluster_labels), 4)
    metrics['davies_bouldin_score'] = round(davies_bouldin_score(data, cluster_labels), 4)

    return metrics