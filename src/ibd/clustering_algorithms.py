from ibd.config import set_seed, SEED
from ibd.utils import intrinsic_metrics

from sklearn.cluster import KMeans, AgglomerativeClustering

import hdbscan as hdb
from hdbscan import HDBSCAN
from hdbscan.validity import validity_index

from sklearn.decomposition import PCA
from sklearn.metrics import (silhouette_score,
                             calinski_harabasz_score,
                             davies_bouldin_score,
                             adjusted_rand_score,
                             normalized_mutual_info_score)

from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage, cut_tree

import itertools
import numpy as np
import pandas as pd
import os

import matplotlib.pyplot as plt

set_seed()

MAX_K = 10  # maximum number of clusters to evaluate for k-means and Ward's clustering

MAX_CONSENSUS_K = 6

HDBSCAN_GRID = {
    'min_cluster_size_pct': [0.1, 0.25, 0.5],  # percentage of total samples to set as min_cluster_size
    'min_samples': [3, 5, 10, 15, 20, None],
    'cluster_selection_method': ['eom', 'leaf']
}

def inertia_elbow_plot(latent_space: np.array, max_k: int = 10):
    """
    Plots the inertia (sum of squared distances to closest cluster center) for KMeans clustering
    for a range of cluster numbers (from 1 to max_k). This helps in identifying the 'elbow' point
    which can be used to determine the optimal number of clusters.
    
    Parameters:
    - latent_space: np.array, the data to be clustered
    - max_k: int, the maximum number of clusters to evaluate
    
    Returns:
    - None (displays a plot)
    """
    inertias = []
    for k in range(1, max_k + 1):
        kmeans = KMeans(n_clusters=k, 
                        n_init=10,
                        init='k-means++',
                        random_state=SEED)
        kmeans.fit(latent_space)
        inertias.append(kmeans.inertia_)
    
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, max_k + 1), inertias, marker='o')
    plt.title('KMeans Inertia Elbow Plot')
    plt.xlabel('Number of Clusters (k)')
    plt.ylabel('Inertia')
    plt.xticks(range(1, max_k + 1))
    plt.grid()
    plt.show()


def within_cluster_dispersion(data, labels, k_means_obj=None):

    if k_means_obj:
        return k_means_obj.inertia_

    Wk = 0
    for c in np.unique(labels):
        cluster_points = data[labels == c]
        if len(cluster_points) > 1:
            centroid = np.mean(cluster_points, axis=0)
            Wk += np.sum((cluster_points - centroid) ** 2)
    return Wk


def gap_statistic(X, cluster_fn, k_range, n_refs=20):
    rng = np.random.RandomState(SEED)
    pca = PCA()
    X_pca = pca.fit_transform(X)

    mins, maxs = np.min(X_pca, axis=0), np.max(X_pca, axis=0)


    gaps, sk = [], []
    for k in k_range:
        labels = cluster_fn(X, k)
        log_Wk = np.log(within_cluster_dispersion(X, labels) + 1e-10)  # Add a small constant to avoid log(0)

        log_Wk_refs = []
        for _ in range(n_refs):
            ref_pca = rng.uniform(mins, maxs, size=X_pca.shape)
            ref_data = pca.inverse_transform(ref_pca)
            ref_labels = cluster_fn(ref_data, k)
            log_Wk_refs.append(np.log(within_cluster_dispersion(ref_data, ref_labels) + 1e-10))  # Add a small constant to avoid log(0)

        gaps.append(np.mean(log_Wk_refs) - log_Wk)
        sk.append(np.std(log_Wk_refs) * np.sqrt(1 + 1 /n_refs))

    return np.array(gaps), np.array(sk)


def best_k_from_gap(gaps, sk, k_range):
    """
    1-SE Rule to select best k
    """
    for i in range(len(k_range) -1):
        if gaps[i] >= gaps[i + 1] - sk[i + 1]:
            return k_range[i]
    return k_range[-1]


def kmeans_gap_statistic(latent_space: np.array, k_range: range, n_refs: int, show_info: bool = True):
    rng = np.random.RandomState(SEED)
    pca = PCA()
    X_pca = pca.fit_transform(latent_space)
    mins, maxs = np.min(X_pca, axis=0), np.max(X_pca, axis=0)

    gaps, sk = [], []
    for k in k_range:
        if k == 1:
            log_Wk = np.log(((latent_space - np.mean(latent_space, axis=0)) ** 2).sum() + 1e-10)  # Add a small constant to avoid log(0)

        else:
            km = KMeans(n_clusters=k, n_init=10, init='k-means++', random_state=SEED).fit(latent_space)
            log_Wk = np.log(km.inertia_ + 1e-10)  # Add a small constant to avoid log(0)

        log_Wk_refs = []
        for _ in range(n_refs):
            ref_pca = rng.uniform(mins, maxs, size=X_pca.shape)
            ref_data = pca.inverse_transform(ref_pca)
            if k == 1:
                log_Wk_ref = np.log(((ref_data - np.mean(ref_data, axis=0)) ** 2).sum() + 1e-10)  # Add a small constant to avoid log(0)
            else:
                km_ref = KMeans(n_clusters=k, n_init=10, init='k-means++', random_state=SEED).fit(ref_data)
                log_Wk_ref = np.log(km_ref.inertia_ + 1e-10)  # Add a small constant to avoid log(0)
            log_Wk_refs.append(log_Wk_ref)

        gaps.append(np.mean(log_Wk_refs) - log_Wk)
        sk.append(np.std(log_Wk_refs) * np.sqrt(1 + 1 /n_refs))

    return np.array(gaps), np.array(sk)


def kmeans_tuning(latent_space: np.array, show_info: bool = True):
    k_range = range(1, MAX_K+1)  # include 1 - test if there is real structure in the data

    cluster_fn = lambda data, k: KMeans(n_clusters=k, n_init=10, init='k-means++', random_state=SEED).fit_predict(data)

    gaps, sk = kmeans_gap_statistic(latent_space, k_range, n_refs=10)
    best_k = best_k_from_gap(gaps, sk, k_range)

    if show_info:
        for k, g, s in zip(k_range, gaps, sk):
            print(f"k={k}: Gap={g:.4f} +/- {s:.4f}")

    if best_k == 1:
        print("Gap statistic suggests k=1, indicating no real structure in the data. Returning -1 for all points.")
        return 1, np.array([-1] * latent_space.shape[0])  # Return all points as noise

    print(f"Gap statistic suggests best k={best_k}")
    best_labels = KMeans(n_clusters=best_k, n_init=10, init='k-means++', random_state=SEED).fit_predict(latent_space)

    return best_k, best_labels


def hdbscan_tuning(latent_space: np.array, show_info: bool):

    n_samples = latent_space.shape[0]
    min_cluster_sizes = [max(2, int(p * n_samples)) for p in HDBSCAN_GRID['min_cluster_size_pct']]  # ensure min_cluster_size is at least 2
    param_grid = {
    # 'min_cluster_size': [5, 8, 10, 15, 20, 25],
    'min_cluster_size': min_cluster_sizes,
    'min_samples': HDBSCAN_GRID['min_samples'],
    'cluster_selection_method': HDBSCAN_GRID['cluster_selection_method']
    }

    print(f"Parameter grid for HDBSCAN tuning: {param_grid}") if show_info else None



    combinations = list(itertools.product(*param_grid.values()))

    best_params = None
    info_grid = {}

    best_validity_index = -np.inf

    for index, c in enumerate(combinations):
        params = dict(zip(param_grid.keys(), c))

        clusterer = HDBSCAN(min_cluster_size=params['min_cluster_size'], 
                          min_samples=params['min_samples'], 
                          cluster_selection_method=params['cluster_selection_method']
                          ).fit(latent_space)
        labels = clusterer.labels_

        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

        if n_clusters < 2:
            continue

        n_noise = list(labels).count(-1)
        noise_fraction = n_noise / len(labels)

        if noise_fraction > 0.5:
            continue

        # Validity index
        validity_idx = validity_index(latent_space.astype(np.float64), labels)

        if validity_idx > best_validity_index:
            best_validity_index = validity_idx

            best_params = params

            mask = labels != -1
            z_clean = latent_space[mask]
            labels_clean = labels[mask]
            metrics = intrinsic_metrics(z_clean, labels_clean)
    
            info_grid['n_clusters'] = n_clusters
            info_grid['n_noise'] = n_noise
            info_grid['noise_fraction'] = round(noise_fraction, 3)
            info_grid['silhouette_score'] = round(metrics['sc'], 3)
            info_grid['calinski_harabasz_score'] = round(metrics['chi'], 3)
            info_grid['davies_bouldin_score'] = round(metrics['dbi'], 3)

    print(f"Best validity index: {best_validity_index:.4f}") if show_info else None

    if best_validity_index <= 0:
        print("Warning: Best validity index is non-positive, indicating poor clustering quality.")
        print("Setting best_labels and soft_labels to -1 for all points.")
        best_validity_index = -np.inf  # Set to negative infinity to indicate no valid clustering found


    if best_validity_index == -np.inf:
        print("No valid clustering found with the given parameter grid.")
        return np.array([-1] * latent_space.shape[0]), np.array([-1] * latent_space.shape[0]), None, None, None
    
    best_clusterer = HDBSCAN(min_cluster_size=best_params['min_cluster_size'], 
                             min_samples=best_params['min_samples'],
                             cluster_selection_method=best_params['cluster_selection_method'],
                             prediction_data=True).fit(latent_space)
    best_labels = best_clusterer.labels_

    # get metrics for best params
    mask = best_labels != -1
    z_clean = latent_space[mask]
    labels_clean = best_labels[mask]
    best_metrics = intrinsic_metrics(z_clean, labels_clean)

    print(f"Metrics (excluding noise) for best params: {best_metrics}") if show_info else None

    # soft labels
    soft_labels = hdb.all_points_membership_vectors(best_clusterer)

    soft_labels = soft_labels.argmax(axis=1)  # get the cluster with the highest membership probability for each point

    print(f"Metrics (soft labels) for best params: {intrinsic_metrics(latent_space, soft_labels)}") if show_info else None

    print(f"INFO grid for best params: {info_grid}") if show_info else None

    return best_labels, soft_labels, best_validity_index, best_params, info_grid


def ward_tuning(latent_space: np.array, show_info: bool = True):

    k_range = range(1, MAX_K+1)  # start from 2 since Ward requires at least 2 clusters

    def cluster_fn(data, k):
        if k == 1:
            return np.zeros(data.shape[0], dtype=int)  # all points in one cluster
        else:
            return AgglomerativeClustering(n_clusters=k, linkage='ward').fit_predict(data)

    gaps, sk = gap_statistic(latent_space, cluster_fn, k_range, n_refs=10)
    best_k = best_k_from_gap(gaps, sk, k_range)

    if show_info:
        for k, g, s in zip(k_range, gaps, sk):
            print(f"k={k}: Gap={g:.4f} +/- {s:.4f}")


    if best_k == 1:
        print("Gap statistic suggests k=1, indicating no real structure in the data. Returning -1 for all points.")
        return 1, np.array([-1] * latent_space.shape[0])  # Return all points as noise

    print(f"Gap statistic suggests best k={best_k}")
    best_labels = AgglomerativeClustering(n_clusters=best_k, linkage='ward').fit_predict(latent_space)

    return best_k, best_labels


def three_clustering(latent_space: np.ndarray, show_info: bool):
    """
    Run k-means, HDBSCAN, and Ward's clustering on the latent space and return the cluster assignments.

    Parameters
    ----------
        latent_space : np.ndarray
            The latent space representations of the data points.
        show_info : bool
            Whether to print information about the clustering process.

    Returns
    -------
        kmeans_labels : np.ndarray
            The cluster assignments from k-means clustering.
        hdbscan_labels : np.ndarray
            The cluster assignments from HDBSCAN clustering.
        ward_labels : np.ndarray
            The cluster assignments from Ward's hierarchical clustering.
    """
    print(f"Running three clustering algorithms on the latent space...")

    print(f"k-means...")
    kmeans_k, kmeans_labels = kmeans_tuning(latent_space, True)
    print(f"HDBSCAN...")
    hdbscan_labels, soft_labels, validity_index, hdbscan_params, info_grid = hdbscan_tuning(latent_space, True)
    print(f"Ward...")
    ward_k, ward_labels = ward_tuning(latent_space, True)

    return kmeans_labels, hdbscan_labels, ward_labels, hdbscan_params


def rank_models(latent_spaces: dict, labels: dict):
    """
    Rank clustering models based on silhouette score
    
    Ranks models from worst to best, then normalises ranks to sum to 1.

    The best model will have the most weight

    Weight is insensitive to abs silhouette score, instead is based on relative ranking
    """

    all_names = list(latent_spaces.keys())
    zs = dict(latent_spaces) # copy to avoid modifying original dict
    labs = dict(labels)

    # remove any models with a single cluster before ranking
    for model_name in list(zs.keys()):
        z = zs[model_name]
        model_labels = labs[model_name]
        n_clusters = len(set(model_labels)) - (1 if -1 in model_labels else 0)
        if n_clusters < 2:
            print(f"Model {model_name} has less than 2 clusters, removing from ranking (weight = 0)")
            zs.pop(model_name)
            labs.pop(model_name)

    scores = {}
    for model_name in zs:
        z = zs[model_name]
        model_labels = labs[model_name]

        # compute silhouette score only on non-noise points
        mask = model_labels != -1
        z_clean = z[mask]
        labels_clean = model_labels[mask]
        
        scores[model_name] = silhouette_score(z_clean, labels_clean)

    # rank models from worst to best
    model_names = list(scores.keys())
    silhouette_scores = np.array([scores[n] for n in model_names], dtype=np.float32)
    ranks = np.argsort(np.argsort(silhouette_scores)) + 1  # ranks from worst to best, 1-indexed

    # normalise ranks to sum to 1
    ranks_dict = dict(zip(model_names, ranks))
    weights_arr = ranks / np.sum(ranks)
    weights = dict(zip(model_names, weights_arr))

    # for any models that were removed due to having less than 2 clusters, assign them a weight of 0
    for model_name in all_names:
        if model_name not in weights:
            weights[model_name] = 0.0
            ranks_dict[model_name] = np.nan  # assign NaN rank for models with less than 2 clusters
            scores[model_name] = np.nan  # assign NaN score for models with less than 2 clusters

    print(f"\nRank-based Weights:")
    for model_name, weight in sorted(weights.items(), key=lambda x: x[1], reverse=True):
        rank = ranks_dict[model_name]
        sc = scores[model_name]

        if rank is np.nan:
            print(f"{model_name} (excluded): sc=N\A rank=N\A weight={weight:.4f} ({weight*100:.1f}%)")
        else:
            print(f"{model_name}: sc={sc:.4f} rank={rank} weight={weight:.4f} ({weight*100:.1f}%)")

    print()

    return weights, scores


def weighted_coassociation_matrix(all_labels: dict, weights: dict, n_samples: int):
    """
    Build weighted co-association matrix from multiple clustering results

    C[i,j] = sum of weights of models that assigned i and j to the same cluster / sum of weights of models that assigned i and j to a cluster (not noise)

    Range: [0,1]
        1 -> always in same cluster across all models (high confidence)
        0 -> never in same cluster across all models 
        0.5 -> in the same cluster in half of the models (ambiguous)

    Parameters
    ----------
    all_labels : dict
        dictionary of model_name: labels
    weights : dict
        dictionary of model_name: weight
    """

    # check all_labels and weights have the same keys
    assert set(all_labels.keys()) == set(weights.keys()), "all_labels and weights must have the same keys"

    # check all labels have the same length
    for model_name, labels in all_labels.items():
        assert len(labels) == n_samples, f"Labels for model {model_name} have length {len(labels)}, expected {n_samples}"


    num = np.zeros((n_samples, n_samples)) # 
    den = np.zeros((n_samples, n_samples)) # 

    for model_name, labels in all_labels.items():

        labels = np.asarray(labels)
        assert len(labels) == n_samples, f"Labels for model {model_name} have length {len(labels)}, expected {n_samples}"

        w = weights[model_name]
        if w == 0: 
            continue  # skip models with zero weight

        valid = labels != -1  # mask for non-noise points
        both = valid[:, None] & valid[None, :]  # mask for pairs where both points are non-noise
        num += w * ((labels[:, None] == labels[None, :]) & both)  # increment numerator for pairs in the same cluster
        den += w * both  # increment denominator for pairs where both points are non-noise

    out = np.zeros((n_samples, n_samples), dtype=float)  

    np.divide(num, den, out=out, where=den > 0)  # compute co-association matrix, avoiding division by zero

    return out


def construct_latent_space_label_dict(dir):
    """
    Construct dictionary of latent spaces from saved .npy files in the specified directory.
    with keys as model names and values as latent space arrays.
    """

    dir = str(dir)  # ensure dir is a string
    if not dir.endswith("/"):
        dir += "/"

    # dict[model_name] = (latent_space, labels)
    results_dict = {}
    
    labels_df = pd.read_csv(dir + "model_labels.csv")
    model_names = labels_df.columns[1:].to_list() # e.g. ae_kmeans

    latent_dir = os.path.join(dir, "latent_spaces")
    for model in model_names:
        z_path = latent_dir + f"/{model.split('_')[0]}_z.npy"
        labels = labels_df[model].values

        if not os.path.exists(z_path):
            print(f"Latent space for {model} not found at {z_path}. Skipping.")
            continue

        z = np.load(z_path)
        results_dict[model] = (z, labels)

    latent_spaces = {model: results_dict[model][0] for model in results_dict.keys()}
    labels = {model: results_dict[model][1] for model in results_dict.keys()}

    # check keys are exactly the same
    assert latent_spaces.keys() == labels.keys(), "Latent space and labels keys do not match."

    return latent_spaces, labels


def largest_merge_gap_k(distance_matrix, max_k=MAX_K):
    """
    Finds k via the largest jump in linkage merge heights using the full dendogram rather than a per-k comparison
    """
    condensed_distance = squareform(distance_matrix, checks=False)
    Z = linkage(condensed_distance, method='average')
    merge_heights = Z[:, 2]  # third column contains the distances at which clusters were merged
    recent_merges = merge_heights[-max_k:]  # get the last (max_k-1) merge heights
    gaps = np.diff(recent_merges)  # compute the gaps between consecutive merge heights
    best_gap_index = np.argmax(gaps)  # index of the largest gap
    best_k = max_k - int(best_gap_index)  # convert index to number of clusters

    return best_k, Z


def pac_score(coassociation_matrix, u1=0.1, u2=0.9):
    """
    Computes the Proportion of Ambiguous Clustering (PAC) score for a given co-association matrix.
    Low PAC = consensus agreed decisively 

    Parameters
    ----------
        coassociation_matrix : np.ndarray
            The co-association matrix derived from multiple clustering results.
        u1 : float
            Lower threshold for defining ambiguous pairs.
        u2 : float
            Upper threshold for defining ambiguous pairs.

    Returns
    -------
        pac : float
            The PAC score, representing the proportion of ambiguous pairs in the co-association matrix.
    """

    n = coassociation_matrix.shape[0]
    upper_tri_indices = np.triu_indices(n, k=1)
    upper_tri_values = coassociation_matrix[upper_tri_indices]
    ambiguous_pairs = np.sum((upper_tri_values > u1) & (upper_tri_values < u2))
    total_pairs = len(upper_tri_values)

    pac = ambiguous_pairs / total_pairs
    return pac


def _consensus_tree(coassociation_matrix):
    """
    One average linkage tree built on distance matrix D (1 - coassociation_matrix) to be used for consensus clustering

    We can cut this tree at different heights to get different numbers of clusters.
    """

    distance = 1 - coassociation_matrix
    np.fill_diagonal(distance, 0)  # ensure diagonal is zero

    linkage_matrix = linkage(squareform(distance, checks=False), method='average') # build the linkage matrix Z
    
    return distance, linkage_matrix

def _cut(linkage_matrix, k):
    """
    Cut the hierarchical clustering tree to form k clusters.
    """

    return cut_tree(linkage_matrix, n_clusters=k).ravel()

def _merge_gap_k(linkage_matrix, max_k):
    """
    Largest gap amongest the last (max_k) merges.
    k can be max_k
    """

    gaps = np.diff(linkage_matrix[-max_k:, 2])  # compute the gaps between the last (max_k) merge heights
    best_gap_index = np.argmax(gaps)  # index of the largest gap
    best_k = max_k - int(best_gap_index)  # convert index to number of clusters

    return best_k

def consensus_k_selection(coassociation_matrix, k_range=range(2, MAX_K+1), distance_matrix=None, linkage_matrix=None):
    """
    Determines the optimal number of clusters (k) for consensus clustering based on the co-association matrix.

    Parameters
    ----------
        coassociation_matrix : np.ndarray
            The co-association matrix derived from multiple clustering results.
        k_range : range
            The range of cluster numbers to consider for evaluation.
        show_info : bool
            Whether to print information about the k selection process.
    
    Returns
    -------
        best_k : int
            The optimal number of clusters determined based on the PAC score.
    """

    if distance_matrix is None or linkage_matrix is None:
        distance_matrix, linkage_matrix = _consensus_tree(coassociation_matrix)

    k_from_merge_gap = _merge_gap_k(linkage_matrix, max_k=max(k_range))

    sc_scores = {}
    for k in k_range:
        labels = _cut(linkage_matrix, k) 
        if len(set(labels)) < 2:
            continue
        sc_scores[k] = silhouette_score(distance_matrix, labels, metric='precomputed')

    k_from_sc = max(sc_scores, key=sc_scores.get) if sc_scores else k_from_merge_gap

    pac = pac_score(coassociation_matrix)
    print(f"Consensus k search (range {k_range}):")
    print(f"Merge gap suggests k={k_from_merge_gap}\n"
          f"Silhouette score suggests k={k_from_sc}\n"
          f"PAC score={pac:.4f}")

    return k_from_merge_gap, k_from_sc, pac


def form_consensus(latent_spaces: dict, labels: dict, n_samples: int, weighted: bool):
    """
    Form a consensus clustering from multiple clustering models using a weighted co-association matrix.

    Parameters
    ----------
        latent_spaces : dict
            A dictionary where keys are model names and values are the corresponding latent space representations (np.ndarray).
        labels : dict
            A dictionary where keys are model names and values are the corresponding cluster assignments (np.ndarray).
        n_samples : int
            The number of samples in the dataset.
        weighted : bool
            Whether to use weighted co-association matrix based on model performance or unweighted.
    Returns
    -------
        consensus_labels : np.ndarray
            The consensus cluster assignments for each data point in the dataset.
    """
    weights, scores = rank_models(latent_spaces, labels)

    if not weighted:
        print("Using unweighted co-association matrix for consensus clustering, setting all model weights to 1.0.")
        # set all weights to 1 if current weight is greater than 0, else 0
        weights = {model: 1.0 if weights[model] > 0 else 0.0 for model in weights.keys()}

    contributors = [m for m in labels if weights[m] > 0]
    print(f"Models contributing to consensus clustering: {contributors}")

    if not contributors:
        print("No models with positive weights contributing to consensus clustering. Returning -1 for all points.")
        return -1, np.array([-1] * n_samples), pd.DataFrame(), np.zeros((n_samples, n_samples)), None,  None, None

    coassociation_matrix = weighted_coassociation_matrix(labels, weights, n_samples)
    distance_matrix, linkage_matrix= _consensus_tree(coassociation_matrix)

    print("Forming consensus clustering using weighted co-association matrix...")
    print(f"Shape of coassociation matrix {coassociation_matrix.shape}")


    n_clusters = [len(set(labels[m][labels[m] >= 0])) for m in contributors]  # count clusters excluding noise (-1)

    min_k = max(2, min(n_clusters))  # ensure at least 2 clusters
    max_k = min(MAX_CONSENSUS_K, max(n_clusters))  # limit max_k to MAX_CONSENSUS_K
    k_range = range(min_k, max(max_k, 2) + 1)  # ensure at least


    if len(k_range) == 1:
        k_gap = k_sc = 2
        pac = pac_score(coassociation_matrix)
    else:
        print(f"Evaluating consensus clustering for k in range({min(k_range)}, {max(k_range)})...")
        k_gap, k_sc, pac = consensus_k_selection(coassociation_matrix, k_range=k_range, distance_matrix=distance_matrix, linkage_matrix=linkage_matrix)

    print(f"Top merge heights from linkage matrix: {np.round(linkage_matrix[-max_k:, 2],3)}")
    print(f"Cluster sizes at k_gap={k_gap}: {np.bincount(_cut(linkage_matrix, k_gap))}")
    print(f"Cluster sizes at k_sc={k_sc}: {np.bincount(_cut(linkage_matrix, k_sc))}")

    k_gap_labels = _cut(linkage_matrix, k_gap)
    k_sc_labels = _cut(linkage_matrix, k_sc)

    print(f"Consensus clustering with k from merge gap: {k_gap} clusters")
    print(f"Metrics for distance_matrix and consensus labels: ")

    # since distance matrix is precomputed, we need to use the 'precomputed' metric for silhouette_score
    k_gap_sc = silhouette_score(distance_matrix, k_gap_labels, metric='precomputed')
    k_gap_chi = calinski_harabasz_score(distance_matrix, k_gap_labels)
    k_gap_dbi = davies_bouldin_score(distance_matrix, k_gap_labels)
    print(f"SC: {k_gap_sc:.4f}, CHI: {k_gap_chi:.4f}, DBI: {k_gap_dbi:.4f}\n")

    print(f"Consensus clustering with k from silhouette score: {k_sc} clusters")
    print(f"Metrics for distance_matrix and consensus labels: ")
    k_sc_sc = silhouette_score(distance_matrix, k_sc_labels, metric='precomputed')
    k_sc_chi = calinski_harabasz_score(distance_matrix, k_sc_labels)
    k_sc_dbi = davies_bouldin_score(distance_matrix, k_sc_labels)
    print(f"SC: {k_sc_sc:.4f}, CHI: {k_sc_chi:.4f}, DBI: {k_sc_dbi:.4f}\n")

    # use merge gap k
    print(f"Using k from merge gap for final consensus clustering: {k_gap} clusters")
    final_labels = k_gap_labels

    print(f"Cluster metrics for each model latent space with consensus labels:")
    for model in latent_spaces.keys():
        # take only _kmeans since evaluating latent space vs consensus labels, not the model's own labels
        if "_kmeans" not in model:
            continue
        metrics = intrinsic_metrics(latent_spaces[model], final_labels)
        model_name = model.split('_')[0]
        print(f"{model_name}: {metrics}\n")


    # create a consensus_info_df 
    consensus_info_df = pd.DataFrame({
        'model_name': list(latent_spaces.keys()),
        'included': [1 if weights[model] > 0 else 0 for model in latent_spaces.keys()],
        'n_clusters': [len(set(labels[model])) - (1 if -1 in labels[model] else 0) for model in latent_spaces.keys()],
        'score': [scores[model] for model in latent_spaces.keys()],
        'weight': [weights[model] for model in latent_spaces.keys()],
        'ari_to_consensus': [adjusted_rand_score(labels[model], final_labels) for model in latent_spaces.keys()],
        'nmi_to_consensus': [normalized_mutual_info_score(labels[model], final_labels) for model in latent_spaces.keys()]
        })
    
    return k_gap, final_labels, consensus_info_df, coassociation_matrix, distance_matrix, linkage_matrix, pac