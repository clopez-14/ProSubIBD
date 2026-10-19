import numpy as np
import pandas as pd

from ibd.k_stability import select_k, hdbscan_subsample
from ibd.config import PROJECT_ROOT, SEED_10
from ibd.clustering_algorithms import MAX_K

DISEASE = "CD"

for seed in SEED_10:
    for dataset in ['ibdome', 'ukb']:
        print(f"Computing stability for seed: {seed}, dataset: {dataset}, disease: {DISEASE}")

        result_dir = PROJECT_ROOT / "outputs" / "model_results" /\
                    f"seed_{seed}" / dataset / f"{dataset}_{DISEASE}"
        
        consensus_info_path = result_dir / "consensus_info.csv"
        if not consensus_info_path.exists():
            print(f"Consensus info file not found for seed: {seed}, dataset: {dataset}, disease: {DISEASE}. Skipping.")
            continue
        consensus_info = pd.read_csv(consensus_info_path)
        included_models = consensus_info[consensus_info["included"] == True]["model_name"].values

        print(f"Computing stability for {len(included_models)} models: {included_models}")

        z_dir = result_dir / "latent_spaces"
        for model_name in included_models:
            nn_name = model_name.split("_")[0]
            cluster_algorithm = model_name.split("_")[1]

            z = np.load(z_dir / f"{nn_name}_z.npy")
            print(f"Computing stability for Model: {model_name}, shape: {z.shape}")

            if cluster_algorithm == "hdbscan":
                print("HDBSCAN")
                for ms in [None,3, 5, 10, 20]:
                    for p in [0.0125, 0.025, 0.05, 0.1]:
                        print(ms, p, hdbscan_subsample(z, p, ms, B=100, frac=0.8, seed=seed))
            elif cluster_algorithm in ["kmeans", "ward"]:
                print(cluster_algorithm)
                k, tab = select_k(z, cluster_algorithm, ks=np.arange(2, MAX_K + 1),
                                B=200, R=99, replace=True, frac=0.8, seed=seed, n_init=10)

                print(k)
                # print rows for table
                for row in tab:
                    print(row)
            else:
                print(f"Unknown clustering algorithm: {cluster_algorithm}")

        print(f"Finished computing stability for seed: {seed}, dataset: {dataset}, disease: {DISEASE}\n\n")