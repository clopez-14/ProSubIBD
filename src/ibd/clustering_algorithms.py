from sklearn.cluster import KMeans, AgglomerativeClustering

import hdbscan as hdb
from hdbscan import HDBSCAN

from ibd.utils import intrinsic_metrics
import itertools
import numpy as np

import matplotlib.pyplot as plt
from ibd.config import set_seed, SEED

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

def kmeans_tuning(latent_space: np.array, show_info: bool = True):
    max_k = 5
    print("Evaluating k=2 to k=5 for KMeans clustering...") if show_info else None

    best_silhouette_score = -1
    best_k = None
    best_labels = None

    for k in range(2, max_k + 1):
        kmeans = KMeans(n_clusters=k, 
                        n_init=10,
                        init='k-means++',
                        random_state=SEED)
        labels = kmeans.fit_predict(latent_space)

        metrics = intrinsic_metrics(latent_space, labels)
        silhouette_score = metrics['silhouette_score']

        if show_info:
            print(f"k={k}: SC = {silhouette_score:.2f}, CHI = {metrics['calinski_harabasz_score']:.2f}, DBI = {metrics['davies_bouldin_score']:.2f}")

        if silhouette_score > best_silhouette_score:
            best_silhouette_score = silhouette_score
            best_k = k
            best_labels = labels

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

    best_composite_score = -np.inf
    best_params = None
    info_grid = {}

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

        # compute metrics only on non-noise points
        mask = labels != -1
        z_clean = latent_space[mask]
        labels_clean = labels[mask]

        metrics = intrinsic_metrics(z_clean, labels_clean)

        # Composite score
        n_cluster_penalty = 0.1 * n_clusters
        noise_penalty = 0.5 * noise_fraction
        composite_score = metrics['silhouette_score'] - n_cluster_penalty - noise_penalty

        if composite_score > best_composite_score:
            best_composite_score = composite_score
            best_params = params

            info_grid['n_clusters'] = n_clusters
            info_grid['n_noise'] = n_noise
            info_grid['noise_fraction'] = round(noise_fraction, 3)
            info_grid['silhouette_score'] = round(metrics['silhouette_score'], 3)
            info_grid['calinski_harabasz_score'] = round(metrics['calinski_harabasz_score'], 3)
            info_grid['davies_bouldin_score'] = round(metrics['davies_bouldin_score'], 3)

    if best_composite_score == -np.inf:
        return None, None, None, None, None
    
    print(f"Best composite score: {best_composite_score:.4f} with params: {best_params}") if show_info else None
    # get labels for best params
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

    # print(f"Returning best labels (including noise), soft labels, best composite score, best params, and info grid.")
    return best_labels, soft_labels, best_composite_score, best_params, info_grid

def ward_tuning(latent_space: np.array, show_info: bool = True):
    best_k = None
    best_silhouette_score = -1
    best_labels = None
    for k in range(2, 6):
        ward = AgglomerativeClustering(n_clusters=k, linkage='ward')
        labels = ward.fit_predict(latent_space)

        metrics = intrinsic_metrics(latent_space, labels)
        silhouette_score = metrics['silhouette_score']

        if show_info:
            print(f"k={k}: SC = {silhouette_score:.2f}, CHI = {metrics['calinski_harabasz_score']:.2f}, DBI = {metrics['davies_bouldin_score']:.2f}")

        if silhouette_score > best_silhouette_score:
            best_silhouette_score = silhouette_score
            best_k = k
            best_labels = labels
    return best_k, best_labels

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
        
        model_sc = metrics['silhouette_score']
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