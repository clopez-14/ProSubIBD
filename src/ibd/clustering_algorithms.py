from sklearn.cluster import KMeans, AgglomerativeClustering

import hdbscan as hdb
from hdbscan import HDBSCAN
from hdbscan.validity import validity_index

from sklearn.decomposition import PCA

import itertools
import numpy as np
import pandas as pd
import os

import matplotlib.pyplot as plt

from ibd.config import set_seed, SEED
from ibd.utils import intrinsic_metrics

set_seed()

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
    k_range = range(1, 6)  # include 1 - test if there is real structure in the data

    cluster_fn = lambda data, k: KMeans(n_clusters=k, n_init=10, init='k-means++', random_state=SEED).fit_predict(data)

    gaps, sk = kmeans_gap_statistic(latent_space, k_range, n_refs=10)
    best_k = best_k_from_gap(gaps, sk, k_range)

    if show_info:
        for k, g, s in zip(k_range, gaps, sk):
            print(f"k={k}: Gap={g:.4f} +/- {s:.4f}")

        print(f"Gap statistic suggests best k={best_k}")

    if best_k == 1:
        print("Gap statistic suggests k=1, indicating no real structure in the data. Returning -1 for all points.")
        return 1, np.array([-1] * latent_space.shape[0])  # Return all points as noise

    best_labels = KMeans(n_clusters=best_k, n_init=10, init='k-means++', random_state=SEED).fit_predict(latent_space)

    return best_k, best_labels


def hdbscan_tuning(latent_space: np.array, show_info: bool):

    param_grid = {
    'min_cluster_size': [5, 8, 10, 15, 20, 25],
    'min_samples': [3, 5, 10, 15, 20, None],
    'cluster_selection_method': ['eom', 'leaf']
    }

    print(f"Parameter grid for HDBSCAN tuning: {param_grid}") if show_info else None

 
    print(f"Latent space shape: {latent_space.shape}") if show_info else None

    combinations = list(itertools.product(*param_grid.values()))
    print(f"Total combinations to evaluate: {len(combinations)}") if show_info else None

    best_params = None
    info_grid = {}

    best_validity_index = -np.inf

    for index, c in enumerate(combinations):
        params = dict(zip(param_grid.keys(), c))

        percent_complete = round((index + 1) / len(combinations), 2) * 100
        if show_info:
            print(f"{percent_complete:.2f}% Complete") if percent_complete % 25 == 0 else None

        clusterer = HDBSCAN(min_cluster_size=params['min_cluster_size'], 
                          min_samples=params['min_samples'], 
                          cluster_selection_method=params['cluster_selection_method']
                          ).fit(latent_space)
        labels = clusterer.labels_

        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

        if n_clusters < 2:
            print(f"Combination {params} resulted in less than 2 clusters, skipping metrics calculation.\n") if show_info else None
            continue

        n_noise = list(labels).count(-1)
        noise_fraction = n_noise / len(labels)

        if noise_fraction > 0.5:
            print(f"Combination {params} resulted in more than 50% noise points, skipping metrics calculation.\n") if show_info else None
            continue

        print(f"n_clusters: {n_clusters}, n_noise: {n_noise}, noise_fraction: {noise_fraction:.2f}") if show_info else None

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

    k_range = range(1, 6)  # start from 2 since Ward requires at least 2 clusters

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

        print(f"Gap statistic suggests best k={best_k}")

    if best_k == 1:
        print("Gap statistic suggests k=1, indicating no real structure in the data. Returning -1 for all points.")
        return 1, np.array([-1] * latent_space.shape[0])  # Return all points as noise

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
    hdbscan_labels, soft_labels, validity_index, best_params, info_grid = hdbscan_tuning(latent_space, True)
    print(f"Ward...")
    ward_k, ward_labels = ward_tuning(latent_space, True)

    return kmeans_labels, hdbscan_labels, ward_labels

def rank_models(latent_spaces: dict, labels: dict):
    """
    Rank clustering models based on silhouette score
    
    Ranks models from worst to best, then normalises ranks to sum to 1.

    The best model will have the most weight

    Weight is insensitive to abs silhouette score, instead is based on relative ranking
    """

    # remove any models with a single cluster before ranking
    for model_name in list(latent_spaces.keys()):
        z = latent_spaces[model_name]
        model_labels = labels[model_name]
        n_clusters = len(set(model_labels)) - (1 if -1 in model_labels else 0)
        if n_clusters < 2:
            print(f"Model {model_name} has less than 2 clusters, removing from ranking.")
            latent_spaces.pop(model_name)
            labels.pop(model_name)

    scores = {}
    for model_name in latent_spaces:
        z = latent_spaces[model_name]
        model_labels = labels[model_name]

        # compute silhouette score only on non-noise points
        mask = model_labels != -1
        z_clean = z[mask]
        labels_clean = model_labels[mask]

        metrics = intrinsic_metrics(z_clean, labels_clean)
        
        model_sc = metrics['sc']
        scores[model_name] = model_sc

    # rank models from worst to best
    model_names = list(scores.keys())
    silhouette_scores = np.array([scores[n] for n in model_names], dtype=np.float32)
    ranks = np.argsort(np.argsort(silhouette_scores)) + 1  # ranks from worst to best, 1-indexed

    # normalise ranks to sum to 1
    weights_arr = ranks / np.sum(ranks)
    weights = dict(zip(model_names, weights_arr))

    print(f"Rank-based Weights:")
    for model_name, weight in sorted(weights.items(), key=lambda x: x[1], reverse=True):
        rank = ranks[model_names.index(model_name)]
        print(f"{model_name}: sc={scores[model_name]} rank={rank} weight={weight:.4f} ({weight*100:.1f}%)")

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

    coassociation_matrix = np.zeros((len(list(all_labels.values())[0]), len(list(all_labels.values())[0])))
    counts = np.zeros((len(list(all_labels.values())[0]), len(list(all_labels.values())[0])))

    for model_name, labels in all_labels.items():
        weight = weights[model_name]
        for i in range(len(labels)):
            for j in range(len(labels)):
                
                # skip if either point is noise (-1)
                if labels[i] == -1 or labels[j] == -1:
                    continue

                counts[i, j] += weight
                if labels[i] == labels[j]:
                    coassociation_matrix[i, j] += weight

    # normalize co-association matrix
    # avoid division by zero
    with np.errstate(divide='ignore', invalid='ignore'):
        coassociation_matrix = np.where(counts > 0, coassociation_matrix / counts, 0)

    return coassociation_matrix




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

    for model in model_names:
        z_path = dir + f"{model.split('_')[0]}_z.npy"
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

def form_consensus(latent_spaces: dict, labels: dict, n_samples: int):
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

    Returns
    -------
        consensus_labels : np.ndarray
            The consensus cluster assignments for each data point in the dataset.
    """
    weights, scores = rank_models(latent_spaces, labels)

    coassociation_matrix = weighted_coassociation_matrix(labels, weights, n_samples)

    print("Forming consensus clustering using weighted co-association matrix...")
    print(f"Shape of coassociation matrix {coassociation_matrix.shape}")

    distance_matrix = 1 - coassociation_matrix


    param_grid = {
        'n_clusters': [2,3,4,5, 6, 7, 8]
    }
    best_score = -np.inf
    best_consensus_labels = None

    print(f"Scanning k (2 to 8) for agglomerative clustering based on SC...")
    for n_clusters in param_grid['n_clusters']:
        agg_clustering = AgglomerativeClustering(n_clusters=n_clusters, metric='precomputed', linkage='average')
        consensus_labels = agg_clustering.fit_predict(distance_matrix)

        metrics = intrinsic_metrics(distance_matrix, consensus_labels)

        if metrics['sc'] > best_score:
            best_score = metrics['sc']
            best_consensus_labels = consensus_labels

    final_labels = best_consensus_labels

    print(f"Best number of clusters: {len(np.unique(final_labels))} with SC: {best_score:.4f}")
    print(f"Metrics for distance_matrix and consensus labels: ")
    print(intrinsic_metrics(distance_matrix, final_labels))

    for model in latent_spaces.keys():
        metrics = intrinsic_metrics(latent_spaces[model], final_labels)
        print(f"{model}: {metrics}\n")

    return final_labels