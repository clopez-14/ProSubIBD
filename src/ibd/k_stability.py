import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA

from hdbscan import HDBSCAN


def clustering_fit_func(alg, k, rng, n_init=10):
    """
    
    Parameters
    ----------
    alg : str
        Clustering algorithm to use ('kmeans' or 'ward').
    k : int
        Number of clusters to fit.
    rng : np.random.Generator
        Random number generator for reproducibility. Draws a fresh random seed for each call.
    n_init : int, optional
        Number of initializations for KMeans (default is 10).
    """
    if alg == "kmeans":
        # a new random state per call, draw from rng, so every resample gets its own k-means initialisation
        return lambda Z: KMeans(n_clusters=k, n_init=n_init, random_state=int(rng.integers(1_000_000_000))).fit_predict(Z)
    elif alg == "ward":
        return lambda Z: AgglomerativeClustering(n_clusters=k, linkage='ward').fit_predict(Z)
    else:
        raise ValueError(f"Unknown algorithm: {alg}")

def resample_jaccard(X, fit ,ref, B, replace, frac, rng: np.random.Generator):
    """
    Per reference cluster: mean over samples of best-match Jaccard on unique sampled patients

    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
        The input data to cluster.
    fit : callable
        A function that takes X and returns cluster labels.
    ref : array-like, shape (n_samples,)
        Reference cluster labels to compare against - labels from clustering all of X.
    B : int
        Number of bootstrap samples to draw.
    replace : bool
        Whether to sample with replacement (bootstrap) (True) or without replacement (subsampling) (False).
    frac : float
        Fraction of samples to draw for each bootstrap sample (only used if replace=False).
    rng : np.random.Generator
        Random number generator
    """
    n = len(X) # number of samples
    ref_ids = np.unique(ref[ref != -1]) # reference cluster ids (ignoring noise)
    out = np.zeros((B, len(ref_ids))) # Jaccard per resample (rows) x cluster (cols)

    for b in range(B): # for each resample
        lab_full = np.full(n, -2) # -2 = not in resample

        if replace:
            # BOOTSTRAP: sample with replacement, so some samples may be repeated, and some may be missing
            idx = rng.integers(0, n, n)
            labs = fit(X[idx]) # cluster resampled data
            unique, first = np.unique(idx, return_index=True) # unique samples + position of first occurrence
            lab_full[unique] = labs[first] # each unique sample gets the label of its first occurrence in the resample
        else:
            # SUBSAMPLE: sample without replacement, so some samples are missing, but no repeats
            idx = rng.choice(n, size=int(frac * n), replace=False) # fraction of samples, no replacement
            lab_full[idx] = fit(X[idx]) # cluster subsampled data, assign labels to the corresponding indices in lab_full

        sampled = lab_full != -2 # mask of samples that were included in the resample

        # loop over reference clusters, compute best-match Jaccard for each
        for j, c in enumerate(ref_ids):
            S = (ref == c) & sampled # members of reference cluster c that were included in the resample
            best = 0.0
            for d in np.unique(lab_full[sampled]): # each cluster found in the resample
                if d < 0:
                    continue

                T = (lab_full == d) & sampled # members of resample cluster d
                best = max(best, np.sum(S & T) / np.sum(S | T)) # Jaccard = |intersetion| / |union|, best match across all clusters in the resample

            out[b, j] = best # best-matching resample cluster for c in this resample

    return out.mean(axis=0)


def stability_curve(X, algo, ks, B, replace, frac, rng, n_init=10):
    """
    Compute stability curve for a given clustering algorithm and range of k values.
    
    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
        The input data to cluster.
    algo : str
        Clustering algorithm to use ('kmeans' or 'ward').
    ks : array-like
        Range of k values to evaluate.
    B : int
        Number of bootstrap samples to draw.
    replace : bool
        Whether to sample with replacement (bootstrap) (True) or without replacement (subsampling) (False).
    frac : float
        Fraction of samples to draw for each bootstrap sample (only used if replace=False).
    rng : np.random.Generator
        Random number generator for reproducibility.
    n_init : int, optional
        Number of initializations for KMeans (default is 10).

    Returns
    -------
    mean_j : array, shape (len(ks),)
        Mean Jaccard index for each k value.
    min_j : array, shape (len(ks),)
        Minimum Jaccard index for each k value. (worst-case stability across reference clusters)
    """

    mean_j, min_j = [], []
    for k in ks:
        fit = clustering_fit_func(algo, k, rng, n_init=n_init) # get clustering function for this k and algorithm
        ref = fit(X) # fit on the full dataset to get reference labels
        jaccard = resample_jaccard(X, fit, ref, B, replace, frac, rng) # per-cluster Jaccard stability across resamples

        mean_j.append(jaccard.mean())
        min_j.append(jaccard.min())

    return np.array(mean_j), np.array(min_j)


def pca_uniform_reference(X, rng: np.random.Generator):
    """
    Generate a PCA-based uniform reference dataset.
    A structureless null dataset: uniform inside the PCA bounding box (same null as gap statistic)
    
    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
        The input data to generate a PCA-based uniform reference from.
    rng : np.random.Generator
        Random number generator for reproducibility.
    Returns
    -------
    X_ref : array-like, shape (n_samples, n_features)
        PCA-based uniform reference data. (Structureless dataset of the same shape as X)
    """
    pca = PCA().fit(X)
    X_pca = pca.transform(X)
    # sample uniformly between the min and max of each PCA dimension, then inverse transform back to original space
    return pca.inverse_transform(rng.uniform(X_pca.min(axis=0), X_pca.max(axis=0), size=X_pca.shape))


def select_k(X, algo, ks, B=50, R=20, replace=True, frac=0.8, seed=42, n_init=10):
    """
    Select the optimal number of clusters based on stability analysis.
    """

    rng = np.random.default_rng(seed)
    obs, obs_min = stability_curve(X, algo, ks, B, replace, frac, rng, n_init=n_init) # observed stability curve for the actual data

    # null stability: R structureless datasets, each run through same procedure, to get null distribution of stability for each k
    # [0] keeps only the mean Jaccard -> null has shape (R, len(ks)), each row is a null stability curve for one reference dataset

    null = np.array([stability_curve(pca_uniform_reference(X, rng), algo, ks, B, replace, frac, rng, n_init=n_init)[0]
                     for _ in range(R)])

    excess = obs - null.mean(axis=0) # how far observed stability is above the null mean for each k
    above = obs > null.max(axis=0) # True if observed stability beats the null max for each k

    # among k's that beat the null, pick the one with the largest excess (observed - null mean), or None if none beat the null
    chosen = ks[int(np.argmax(np.where(above, excess, -np.inf)))] if above.any() else None

    # create a table of results for each k, including observed stability, null mean and max, excess, and whether it beats the null
    table = [dict(k=k, stability=o, min_cluster=m, null_mean=nm, null_max =nx, excess=e, above_null=bool(a))
             for k, o, m, nm, nx, e, a in zip(ks, obs, obs_min, null.mean(axis=0), null.max(axis=0), excess, above)]

    return chosen, table

"""
HDBSCAN: subsampling without replacement
"""

def hdbscan_subsample(X, min_cluster_pct, min_samples=None, B=50, frac=0.8, seed=42, selection="eom"):
    """
    Compute stability curve for HDBSCAN using subsampling without replacement.
    """

    rng = np.random.default_rng(seed)
    n = len(X)
    mk = lambda m: HDBSCAN(min_cluster_size=max(5, round(min_cluster_pct * m)), 
                           min_samples=min_samples, cluster_selection_method=selection)

    ref = mk(n).fit_predict(X) # reference clustering on full dataset

    ref_ids = np.unique(ref[ref != -1])

    ks, noise, J = [], [], np.zeros((B, len(ref_ids)))

    for b in range(B):
        idx = rng.choice(n, size=int(frac * n), replace=False)

        lab = mk(len(idx)).fit_predict(X[idx])

        ks.append(len(np.unique(lab[lab != -1])))
        noise.append(np.sum(lab == -1) / len(idx)) # (lab == -1).mean()


        for j, c in enumerate(ref_ids):
            S = ref[idx] == c
            best = 0.0
            for d in np.unique(lab[lab != -1]):
                T = lab == d
                best = max(best, np.sum(S & T) / np.sum(S | T))

            J[b, j] = best

    return dict(ref_k = len(ref_ids), jaccard = J.mean(axis=0) if len(ref_ids) else np.array([]), 
                k_counts = np.bincount(ks), noise_frac=float(np.mean(noise)))