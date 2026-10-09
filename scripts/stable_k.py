import numpy as np
from ibd.k_stability import select_k, hdbscan_subsample
from ibd.config import PROJECT_ROOT
from ibd.clustering_algorithms import MAX_K

seed = 42

for dataset in ['joint', 'ibdome', 'ukb']:
    for disease in ['CD', 'UC']:
        print(f"Dataset: {dataset}, Disease: {disease}")
        z_dir = PROJECT_ROOT / "outputs" / "model_results" /\
                f"seed_{seed}" / dataset / f"{dataset}_{disease}" / "latent_spaces"
        z = np.load(z_dir / "vgae_z.npy")

        for algo in ["kmeans", "ward"]:
            k, tab = select_k(z, algo, ks=np.arange(2, MAX_K + 1),
                            B=200, R=50, replace=True, frac=0.8, seed=seed, n_init=10)

            print(algo, k)
            # print rows for table
            for row in tab:
                print(row)

        print("HDBSCAN")
        for ms in [None,3, 5, 10, 20]:
            for p in [0.0125, 0.025, 0.05, 0.1]:
                print(ms, p, hdbscan_subsample(z, p, ms, B=100, frac=0.8, seed=seed))