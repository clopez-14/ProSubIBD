"""
khat_all.py -- subsample distribution of the selected number of clusters (k_hat) for k-means, Ward and HDBSCAN,
compared with a structureless (PCA-uniform) null.

Idea: repeatedly take 80% of the patients (WITHOUT replacement), run a k selector on the subsample, and count how
often each k is chosen. Then do the same on R structureless datasets. A k is supported only if it is chosen often
AND more often than in every null dataset. k = 0 (HDBSCAN only) means "DBCV gate rejected: no clusters".

Usage as a script:
    python khat_all.py --z path/to/vgae_z.npy --seed 42 --B 100 --R 20 --n_jobs 8 --out khat_vgae.json
Usage as a module:
    from khat_all import run_all; results = run_all(z, seed=42)
"""
import argparse
import json
import warnings
from collections import Counter
from functools import partial
from itertools import product
import os

import numpy as np
from joblib import Parallel, delayed
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from hdbscan import HDBSCAN
from hdbscan.validity import validity_index

from ibd.config import PROJECT_ROOT, SEED_10
import pandas as pd


# =====================================================================================================
# 1. Cluster labels for every k (k-means or Ward)
# =====================================================================================================
def labels_by_k(X, ks, algo, seed):
    """Return {k: labels} for each k in ks.
    Ward: build the dendrogram once and cut it at each k (cheap, deterministic).
    k-means: fit separately for each k (n_init=3 restarts for speed)."""
    if algo == "ward":
        Z = linkage(X, "ward")                                     # full Ward tree
        return {k: fcluster(Z, k, "maxclust") - 1 for k in ks}     # cut into k clusters; labels start at 0
    if algo == "kmeans":
        return {k: KMeans(k, n_init=3, random_state=seed).fit_predict(X) for k in ks}
    raise ValueError(f"unknown algo {algo!r}")


def wss(X, lab):
    """Within-cluster sum of squares for any labelling (Ward has no .inertia_, so compute it directly)."""
    return sum(((X[lab == c] - X[lab == c].mean(0)) ** 2).sum() for c in np.unique(lab))


# =====================================================================================================
# 2. Selectors: each takes (X, ks, seed) and returns one chosen k
# =====================================================================================================
def k_silhouette(X, ks, seed, algo="kmeans"):
    """k with the highest mean silhouette. Silhouette is undefined at k=1, so ks must start at 2."""
    labs = labels_by_k(X, ks, algo, seed)
    return ks[int(np.argmax([silhouette_score(X, labs[k]) for k in ks]))]


def k_gap(X, ks, seed, algo="kmeans", n_ref=10):
    """Tibshirani gap statistic with the 1-SE rule. ks may start at 1 (k=1 means 'no clusters').
    The same algorithm is used for the data and for the uniform reference datasets."""
    rng = np.random.default_rng(seed)
    pca = PCA().fit(X)                                             # references are uniform in the PCA-aligned box
    Xp = pca.transform(X)
    lo, hi = Xp.min(0), Xp.max(0)
    obs_labs = labels_by_k(X, ks, algo, seed)
    obs = np.log([wss(X, obs_labs[k]) for k in ks])                # log W_k on the real data
    ref = []
    for _ in range(n_ref):
        R = pca.inverse_transform(rng.uniform(lo, hi, Xp.shape))   # one structureless reference dataset
        ref_labs = labels_by_k(R, ks, algo, seed)
        ref.append([np.log(wss(R, ref_labs[k])) for k in ks])      # log W_k on that reference
    ref = np.array(ref)
    gap = ref.mean(0) - obs                                        # Gap(k) = E*[log W_k] - log W_k
    s = ref.std(0) * np.sqrt(1 + 1 / n_ref)                        # standard error of the reference mean
    for i in range(len(ks) - 1):                                   # smallest k with Gap(k) >= Gap(k+1) - s(k+1)
        if gap[i] >= gap[i + 1] - s[i + 1]:
            return ks[i]
    return ks[-1]                                                  # rule never satisfied -> top of range (warning sign)


def make_selector(kind, algo):
    """make_selector('gap', 'ward') -> function (X, ks, seed) -> k."""
    return partial(k_gap if kind == "gap" else k_silhouette, algo=algo)


def default_dbcv(clusterer, X, lab, full=True):
    """DBCV via the `hdbscan` package (pip install hdbscan). REPLACE with your pipeline's DBCV function so this
    matches the selection you actually used.
    
    full:
        false --> cluster.relative_validity_ (fast; needs gen_min_span_tree=True in the fit)
        true  --> hdbscan.validity.validity_index (slow; but exact DBCV)
    
    """
    from hdbscan.validity import validity_index
    if len(np.unique(lab[lab != -1])) < 2:                         # DBCV needs at least 2 clusters
        return -np.inf

    if full:
        return validity_index(X.astype(np.float64), lab, metric="euclidean")

    else:
        return float(clusterer.relative_validity_)



DEFAULT_HDB_GRID = dict(pct=[0.015, 0.025, 0.05, 0.1, 0.25],       # min_cluster_size as a fraction of sample size
                        ms=[3, 5, 10, None],                       # min_samples (None -> equals min_cluster_size)
                        sel=["eom", "leaf"])                       # cluster_selection_method


def hdbscan_selector(X, ks, seed, grid=None, dbcv_fn=default_dbcv, dbcv_min=0.0, full_dbcv=True):
    """Mimic the pipeline on one subsample: grid-search HDBSCAN by DBCV, then apply the DBCV gate.
    Returns the number of clusters of the best configuration, or 0 if its DBCV < dbcv_min (no structure)."""
    n = len(X)
    grid = grid or DEFAULT_HDB_GRID
    best, best_k = -np.inf, 0
    for pct, ms, sel in product(grid["pct"], grid["ms"], grid["sel"]):
        c = HDBSCAN(min_cluster_size=max(5, round(pct * n)),     # scales with the (sub)sample size
                      min_samples=ms, cluster_selection_method=sel,
                      gen_min_span_tree=True).fit(X)
        score = dbcv_fn(c, X, c.labels_, full=full_dbcv)
        if score > best:
            best, best_k = score, len(np.unique(c.labels_[c.labels_ != -1]))   # non-noise clusters of the best config
    return best_k if best >= dbcv_min else 0


# =====================================================================================================
# 3. k_hat distribution over subsamples, and the null comparison
# =====================================================================================================
def _one(X, selector, ks, idx, seed):
    """Run the selector on one subsample; clip results above the top of the range into the last bin."""
    return min(selector(X[idx], ks, seed), ks[-1])


def khat_distribution(X, selector, ks, B=100, frac=0.8, seed=0, n_jobs=1):
    """P(k_hat = k) over B subsamples drawn WITHOUT replacement (duplicates would distort distances)."""
    rng = np.random.default_rng(seed)
    n = len(X)
    jobs = [(rng.choice(n, int(frac * n), replace=False), int(rng.integers(1_000_000_000))) for _ in range(B)]
    out = Parallel(n_jobs=n_jobs)(delayed(_one)(X, selector, ks, idx, s) for idx, s in jobs)
    counts = Counter(out)
    return {k: counts.get(k, 0) / B for k in ks}                   # includes zeros for unchosen k


def pca_uniform_reference(X, rng):
    """Structureless dataset with the same shape and per-axis spread as X (the gap statistic's null)."""
    pca = PCA().fit(X)
    Xp = pca.transform(X)
    return pca.inverse_transform(rng.uniform(Xp.min(0), Xp.max(0), Xp.shape))


def khat_with_null(X, selector, ks, B=100, R=20, frac=0.8, seed=0, n_jobs=1):
    """Observed P(k_hat=k) next to the same quantity on R structureless datasets."""
    rng = np.random.default_rng(seed)
    obs = khat_distribution(X, selector, ks, B, frac, seed, n_jobs)
    null = np.array([[khat_distribution(pca_uniform_reference(X, rng), selector, ks, B, frac,
                                        int(rng.integers(1_000_000_000)), n_jobs)[k] for k in ks]
                     for _ in range(R)])                           # shape (R, len(ks))
    assert null.shape == (R, len(ks))
    return [dict(k=int(k), p_obs=obs[k], null_mean=float(null[:, i].mean()), null_max=float(null[:, i].max()),
                 beats_null=bool(obs[k] > null[:, i].max())) for i, k in enumerate(ks)]


# =====================================================================================================
# 4. Run everything for one latent space
# =====================================================================================================
def run_all(z, seed=0, B=100, R=20, frac=0.8, n_jobs=1, k_max=9, hdb_B=None, hdb_R=None,
            grid=None, dbcv_fn=default_dbcv, dbcv_min=0.0, algos=("kmeans", "ward", "hdbscan")):
    """Return {name: table} for k-means/Ward (silhouette and gap) and HDBSCAN.
    HDBSCAN is far slower (a full grid with DBCV per subsample), so it can use smaller hdb_B / hdb_R."""
    hdb_B, hdb_R = hdb_B or B, hdb_R or R
    res = {}
    for algo in [a for a in algos if a != "hdbscan"]:
        for kind, ks in [("silhouette", list(range(2, k_max + 1))), ("gap", list(range(1, k_max + 1)))]:
            res[f"{algo}_{kind}"] = khat_with_null(z, make_selector(kind, algo), ks, B, R, frac, seed, n_jobs)
    if "hdbscan" in algos:
        sel = partial(hdbscan_selector, grid=grid, dbcv_fn=dbcv_fn, dbcv_min=dbcv_min)
        res["hdbscan"] = khat_with_null(z, sel, list(range(0, 8)), hdb_B, hdb_R, frac, seed, n_jobs)
    return res


def print_results(res):
    """Print each table; '*' marks k whose frequency beats the null maximum."""
    for name, rows in res.items():
        print(f"\n{name}   (k, P_obs, null_mean, null_max)")
        for r in rows:
            if r["p_obs"] > 0 or r["null_max"] > 0:
                print(f"  k={r['k']}  {r['p_obs']:.2f}  {r['null_mean']:.2f}  {r['null_max']:.2f} "
                      f"{'*' if r['beats_null'] else ''}")



B = 200 # n. subsamples per dataset (k-means/Ward)
R = 50 # n. null datasets (k-means/Ward)

hdb_B = B # n. subsamples for HDBSCAN (it is slow)
hdb_R = R

n_jobs = 4

DISEASE = "CD"

if __name__ == "__main__":
    for seed in [1, 20]: # SEED_10
        for dataset in ['ibdome', 'ukb']:
            for disease in ['CD']:
                print(f"Running k_hat for seed: {seed}, dataset: {dataset}, disease: {disease}")
                outputs_dir = PROJECT_ROOT / "outputs" / "model_results" / f"seed_{seed}" / f"{dataset}" / f"{dataset}_{disease}"
                latent_dir = os.path.join(outputs_dir, "latent_spaces")

                consensus_info_path = os.path.join(outputs_dir, "consensus_info.csv")

                if not os.path.exists(consensus_info_path):
                    print(f"Consensus info file not found for seed: {seed}, dataset: {dataset}, disease: {disease}. Skipping.")
                    continue
                consensus_info = pd.read_csv(consensus_info_path)
                included_models = consensus_info[consensus_info["included"] == True]["model_name"].values
                print(f"Computing stability for {len(included_models)} models: {included_models}")
                for model_name in included_models:
                    nn_name = model_name.split("_")[0]
                    cluster_algorithm = model_name.split("_")[1]

                    z_path = os.path.join(latent_dir, f"{nn_name}_z.npy")

                    print(f"{nn_name} z")

                    res = run_all(np.load(z_path), seed=seed, B=B, R=R, n_jobs=n_jobs, hdb_B=hdb_B, hdb_R=hdb_R)
                    print_results(res)

                    print(f"\n\n\n")