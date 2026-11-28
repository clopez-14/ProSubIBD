"""
Visualize IG attribution results from src/ibd model outputs, for all 5
models (AE, DAE, BetaVAE, VGAE, ARVGA) and both cohorts (IBDome-CD, UKB-CD).

Reads directly from outputs/model_results/seed_{seed}/{cohort} folders, and saves figures to outputs/model_results/figures/{cohort}/seed_{seed}/

Expects, per cohort/seed folder:
    {model}_ig_attributions.csv     (protein, z_0, z_1, ..., z_k)
    {model}_aggregated_importance.csv  (protein, importance_score)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy.stats import spearmanr
import os

from ibd.config import PROJECT_ROOT
from ibd.plotting import set_style, label_venn_regions

set_style()

seed = 1
RESULTS_ROOT = PROJECT_ROOT / "outputs" / "model_results" 
DATASETS = ["ibdome", "ukb"]
COHORTS = ["ibdome_CD", "ukb_CD"]

cohort_name_map = {
    "ibdome_CD": "IBDome CD",
    "ukb_CD": "UK-B CD"
}

latent_dim_map = {
    'z_0': 'Dim 1',
    'z_1': 'Dim 2',
    'z_2': 'Dim 3',
    'z_3': 'Dim 4',
    'z_4': 'Dim 5',
    'z_5': 'Dim 6',
    'z_6': 'Dim 7',
    'z_7': 'Dim 8' # max dim from training is 8, so we only have z_0 to z_7
}

model_name_map = {
    "ae": "AE",
    "dae": "DAE",
    "betavae": "BetaVAE",
    "vgae": "VGAE",
    "arvga": "ARVGA"
}


def load_cohort_results(run_dir, models: list):
    print(f"[{cohort}] using run: {run_dir}")
    attr_dir = run_dir / "attribution_analysis"
    if not os.path.exists(attr_dir):
        raise FileNotFoundError(f"Attribution analysis directory does not exist: {attr_dir}")

    latent_data, importance_data = {}, {}
    for m in models:
        attr_path = attr_dir / f"{m}_ig_attributions.csv"
        if attr_path.exists():
            attr_df = pd.read_csv(attr_path, index_col='protein') # sorted by l2 importance score
            print(f"Attribution df columns: {attr_df.columns}")

            # latent data is all the attributions for each protein across all latent dimensions (z_0, z_1, ..., z_k) only
            # take all but last two columns (importance_l2 and importance_abs_mean) which are aggregated importance scores
            latent_data[m] = attr_df.iloc[:, :-2].copy()
            # print cols
            print(f"Latent data columns for {m}: {latent_data[m].columns}")

            # importance data is the aggregated importance scores for each protein
            importance_data[m] = attr_df['importance_l2'].copy()

            print(f"Importance data for {m}: {importance_data[m].head()}")
        else:
            print(f"Attribution file not found for model {m} in {attr_dir}, skipping.")
    return latent_data, importance_data, run_dir


# ======================================================================
# per-model plots (one cohort at a time)
# ======================================================================
def plot_latent_heatmap(model_name, cohort, latent_df, importance_series=None, top_n=25, out_dir=None):
    df = latent_df.copy()
    if importance_series is not None:
        order = importance_series.reindex(df.index).sort_values(ascending=False).index
        df = df.reindex(order)
    if top_n:
        df = df.iloc[:top_n]

    fig, ax = plt.subplots(figsize=(6, max(6, 0.22 * len(df))))
    sns.heatmap(df, cmap="viridis", ax=ax, cbar_kws={"label": "|attribution|"})
    ax.set_title(f"{cohort_name_map.get(cohort, cohort)} - {model_name_map.get(model_name, model_name)}: Attribution per Latent Dim (Top {top_n})")
    ax.set_xlabel("Latent dimension")
    ax.set_xticklabels([latent_dim_map.get(z, z) for z in df.columns])
    ax.set_ylabel("Protein")
    plt.tight_layout()
    if out_dir is not None:
        fig.savefig(out_dir / f"{model_name}_latent_heatmap.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_top_importance(model_name, cohort, importance_series, top_n=10, out_dir=None):
    top = importance_series.sort_values(ascending=False).head(top_n)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh(top.index[::-1], top.values[::-1], color="#4C72B0")
    ax.set_xlabel("Aggregated importance score")
    ax.set_ylabel("Protein")
    ax.set_title(f"{cohort_name_map.get(cohort, cohort)} - {model_name_map.get(model_name, model_name)}: Top {top_n} Proteins by Aggregated Importance")
    plt.tight_layout()
    if out_dir is not None:
        fig.savefig(out_dir / f"{model_name}_top_importance.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


# ======================================================================
# cross-model comparison, within one cohort
# (only using aggregated importance -- latent axes aren't aligned
# across independently-trained models, so per-z comparison is meaningless)
# ======================================================================
def cross_model_comparison(cohort, importance_data, top_k=10, out_dir=None):
    combined = pd.DataFrame(importance_data)  # proteins x models
    combined_ranked = combined.rank(ascending=False)

    corr = combined.corr(method="spearman")
    # left = spearman, right = jaccard overlap of top-k proteins
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    ax = axes[0]
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax)
    ax.set_xlabel("Model")
    ax.set_ylabel("Model")
    ax.set_xticklabels([model_name_map.get(m, m) for m in combined.columns], rotation=45, ha="right")
    ax.set_yticklabels([model_name_map.get(m, m) for m in combined.columns], rotation=0)
    ax.set_title(f"Spearman rank correlation", fontsize=16, fontweight="bold")

    top_sets = {m: set(combined[m].sort_values(ascending=False).head(top_k).index) for m in combined.columns}
    overlap = pd.DataFrame(index=combined.columns, columns=combined.columns, dtype=float)
    for m1 in combined.columns:
        for m2 in combined.columns:
            inter = len(top_sets[m1] & top_sets[m2])
            union = len(top_sets[m1] | top_sets[m2])
            overlap.loc[m1, m2] = inter / union if union else 0.0

    ax = axes[1]
    # plt.figure(figsize=(6, 5))
    sns.heatmap(overlap.astype(float), annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, ax=ax)
    ax.set_xlabel("Model")
    ax.set_ylabel("Model")
    ax.set_xticklabels([model_name_map.get(m, m) for m in combined.columns], rotation=45, ha="right")
    ax.set_yticklabels([model_name_map.get(m, m) for m in combined.columns], rotation=0)
    ax.set_title(f"Top-{top_k} Jaccard Overlap", fontsize=16, fontweight="bold")
    fig.suptitle(f"{cohort_name_map.get(cohort, cohort)}: Cross-Model Agreement of Protein Importance", 
                 fontsize=18, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    if out_dir is not None:
        fig.savefig(out_dir / f"cross_model_agreement.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    combined_ranked["mean_rank"] = combined_ranked.mean(axis=1)
    combined_ranked["n_in_top_k"] = (combined_ranked[list(importance_data.keys())] <= top_k).sum(axis=1)
    consensus = combined_ranked.sort_values(["n_in_top_k", "mean_rank"], ascending=[False, True])
    if out_dir is not None:
        consensus.to_csv(out_dir / f"consensus_protein_ranking.csv")

    top_consensus = consensus.head(10)
    # if len importance data < 3 plot venn diagram, else plot bar chart of number of models where protein is in top-k

    

    if len(importance_data) < 3:
        from matplotlib_venn import venn2, venn3
        fig, ax = plt.subplots(figsize=(6, 6))
        model_list = list(importance_data.keys())
        sets_list = [top_sets[m] for m in model_list]
        if len(importance_data) == 2:
            v= venn2(sets_list, 
                  set_labels=[model_name_map.get(m, m) for m in model_list])
            label_venn_regions(v, sets_list, ['10', '01', '11'], font_size=12)

        elif len(importance_data) == 3:
            v=venn3(sets_list, 
                    set_labels=[model_name_map.get(m, m) for m in model_list])
            label_venn_regions(v, sets_list, ['100', '010', '001', '110', '101', '011', '111'], font_size=12)
        ax.set_title(f"{cohort_name_map.get(cohort, cohort)}: Top-{top_k} Protein Overlap Across Models", fontsize=16, fontweight="bold")
        plt.tight_layout()
        if out_dir is not None:
            fig.savefig(out_dir / f"consensus_proteins_venn.png", dpi=120, bbox_inches="tight")
        plt.close(fig)
    else:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.barh(top_consensus.index[::-1], top_consensus["n_in_top_k"][::-1], color="#55A868")
        ax.set_xlabel(f"Number of models where protein is in top-{top_k}")
        ax.set_ylabel("Protein")
        ax.set_title(f"{cohort_name_map.get(cohort, cohort)}: Consensus Top Proteins Across Models", fontsize=16, fontweight="bold")
        ax.set_xticks(range(0, len(importance_data) + 1))
        plt.tight_layout()
        if out_dir is not None:
            fig.savefig(out_dir / f"consensus_proteins_barchart.png", dpi=120, bbox_inches="tight")
        plt.close(fig)

    return consensus


# ======================================================================
# Cross-cohort comparison, per model
# (does the same model agree with itself across cohorts?)
# ======================================================================
def cross_cohort_comparison(importance_ibdome, importance_ukb, out_dir=None):
    shared_models = sorted(set(importance_ibdome) & set(importance_ukb))
    rows = []
    for m in shared_models:
        merged = pd.concat([importance_ibdome[m].rename("IBDOME"), importance_ukb[m].rename("UKB")], axis=1).dropna()
        rho = spearmanr(merged["IBDOME"], merged["UKB"]).correlation
        rows.append({"model": m, "spearman_IBDOME_vs_UKB": rho})
    result = pd.DataFrame(rows).sort_values("spearman_IBDOME_vs_UKB", ascending=False)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_title("Does each model rank proteins similarly in IBDOME vs UKB?", fontsize=16, fontweight="bold")
    ax.bar(result["model"], result["spearman_IBDOME_vs_UKB"], color="#C44E52"),
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Spearman rho (IBDOME importance vs UKB importance)")
    ax.set_xlabel("Model")
    ax.set_title("Does each model rank proteins similarly in IBDOME vs UKB?")
    plt.tight_layout()
    if out_dir is not None:
        fig.savefig(out_dir / "ibdome_vs_ukb_agreement_per_model.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    if out_dir is not None:
        result.to_csv(out_dir / "ibdome_vs_ukb_agreement_per_model.csv", index=False)
    return result


# all model latent heatmaps on one figure, for each cohort
def plot_all_latent_heatmaps(cohort, latent_data, importance_data=None, top_n=10, out_dir=None):
    n_models = len(latent_data)
    cols = 2
    rows = (n_models + cols - 1) // cols
    print(f"[{cohort}] plotting all latent heatmaps: {n_models} models, {rows} rows x {cols} cols")
    fig, axes = plt.subplots(rows, cols, figsize=(8 * cols, max(6, 0.22 * top_n) * rows))
    axes = axes.flatten() if n_models > 1 else [axes]
    for i, (m, latent_df) in enumerate(latent_data.items()):
        ax = axes[i] if n_models > 1 else axes
        df = latent_df.copy()
        if importance_data is not None and m in importance_data:
            order = importance_data[m].reindex(df.index).sort_values(ascending=False).index
            df = df.reindex(order)
        if top_n:
            df = df.iloc[:top_n]
        sns.heatmap(df, cmap="viridis", ax=ax, cbar_kws={"label": "|attribution|"})
        ax.set_title(f"{model_name_map.get(m, m)}")
        ax.set_xlabel("Latent dimension")
        ax.set_ylabel("Protein")
        ax.set_xticklabels([latent_dim_map.get(z, z) for z in df.columns])
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])  # remove unused subplots
    fig.suptitle(f"{cohort_name_map.get(cohort, cohort)}: All Models - Attribution per Latent Dim (Top {top_n})", fontsize=18, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    if out_dir is not None:
        fig.savefig(out_dir / f"all_models_latent_heatmaps.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

# ======================================================================
# per-latent-component top-protein table (the explicit "per z" answer,
# complementing the heatmap with an actual readable table)
# ======================================================================
def top_proteins_per_latent_dim(model_name, cohort, latent_df, top_n=5):
    """Long-format table: for each latent dim, the top-N proteins by attribution."""
    rows = []
    for z_col in latent_df.columns:
        top = latent_df[z_col].sort_values(ascending=False).head(top_n)
        for rank, (protein, val) in enumerate(top.items(), start=1):
            rows.append({
                "cohort": cohort, "model": model_name, "latent_dim": z_col,
                "rank": rank, "protein": protein, "attribution": val
            })
    long_table = pd.DataFrame(rows)
    wide_table = long_table.pivot(index="rank", columns="latent_dim", values="protein")
    return long_table, wide_table


# ======================================================================
# run everything
# ======================================================================
if __name__ == "__main__":
    all_importance = {}

    all_models = ["ae", "dae", "betavae", "vgae", "arvga"]
    for cohort in COHORTS:
        d = cohort.split("_")[0]
        if d not in DATASETS:
            print(f"Skipping cohort {cohort} because its dataset {d} is not in DATASETS={DATASETS}")
            continue
        run_dir = PROJECT_ROOT / "outputs" / "model_results" / f"seed_{seed}" / d / cohort
        if not run_dir.exists():
            raise FileNotFoundError(f"Run directory does not exist: {run_dir}")
        consensus_info_df = pd.read_csv(run_dir / "consensus_info.csv")

        included_models = consensus_info_df[consensus_info_df["included"] == 1]["model_name"].tolist()

        included_models = set([m.split("_")[0] for m in included_models])
        print(f"[{cohort}] included models for consensus: {included_models}")

        latent_data, importance_data, run_dir = load_cohort_results(run_dir, models=all_models)

        out_dir = run_dir / "attribution_analysis" / "all_models"
        os.makedirs(out_dir, exist_ok=True)

        print(f"  models with latent attributions: {list(latent_data.keys())}")
        print(f"  models with aggregated importance: {list(importance_data.keys())}")

        plot_all_latent_heatmaps(cohort, latent_data, importance_data, top_n=10, out_dir=out_dir)

        all_long_tables = []
        for m, df in latent_data.items():
            imp = importance_data.get(m)
            plot_latent_heatmap(m, cohort, df, imp, out_dir=out_dir)

            long_table, wide_table = top_proteins_per_latent_dim(m, cohort, df, top_n=5)
            all_long_tables.append(long_table)
            wide_table.to_csv(out_dir / f"{m}_top_proteins_per_latent_dim.csv")
            print(f"\n  [{cohort}] {m.upper()} -- top proteins per latent dim:")
            print(wide_table.to_string())

        if all_long_tables:
            pd.concat(all_long_tables, ignore_index=True).to_csv(
                out_dir / f"all_models_top_proteins_per_latent_dim.csv", index=False
            )

        for m, s in importance_data.items():
            plot_top_importance(m, cohort, s, top_n=10,out_dir=out_dir)

        for model_list in [all_models, included_models]:
            latent_data, importance_data, run_dir = load_cohort_results(run_dir, models=model_list)
            if model_list == included_models:
                out_dir = run_dir / "attribution_analysis" / "consensus_only"
                os.makedirs(out_dir, exist_ok=True)

            if len(importance_data) >= 2:
                # sort by ae, dae, betavae, batchvae, vgae, arvga
                importance_data = {k: importance_data[k] for k in sorted(importance_data.keys(), key=lambda x: all_models.index(x))}
                consensus = cross_model_comparison(cohort, importance_data, top_k=10,out_dir=out_dir)
                print(f"\n  [{cohort}] top consensus proteins:")
                print(consensus[["mean_rank", "n_in_top_k"]].head(10))

        all_importance[cohort] = importance_data

    cross_cohort_out_dir = PROJECT_ROOT / "outputs" / "model_results" / f"seed_{seed}" / "cross_cohort_comparison"
    os.makedirs(cross_cohort_out_dir, exist_ok=True)
    if len(all_importance) == 2:
        ibdome_ukb_result = cross_cohort_comparison(all_importance["ibdome_CD"], all_importance["ukb_CD"], out_dir=cross_cohort_out_dir)
        print("\nIBDOME vs UKB agreement per model:")
        print(ibdome_ukb_result)

    print(f"\nAll plots saved to {out_dir}")

def permutation_test_consensus(importance_data, top_k=10, n_permutations=10000, random_state=seed):
    combined = pd.DataFrame(importance_data)  # proteins x models
    proteins = combined.index.tolist()
    models = combined.columns.tolist()

    ranked = combined.rank(ascending=False)
    observed_n_in_top_k = (ranked <= top_k).sum(axis=1)

    rng = np.random.default_rng(random_state)
    rank_matrix = ranked.values

    null_max = np.zeros(n_permutations)
    for i in range(n_permutations):
        perm = np.empty_like(rank_matrix)
        for j in range(rank_matrix.shape[1]):
            perm[:, j] = rng.permutation(rank_matrix[:, j])
        null_max[i] = (perm <= top_k).sum(axis=1).max()

    fwer_pvals = pd.Series(
        {p: (null_max >= observed_n_in_top_k[p]).mean() for p in proteins}
    )     

    result = pd.DataFrame({
        "observed_n_in_top_k": observed_n_in_top_k,
        "fwer_pvalue": fwer_pvals,
    }).sort_values(["observed_n_in_top_k", "fwer_pvalue"], ascending=[False, True])
    return result, null_max


# run for each cohort, using the importance_data dict already loaded from the main script
permutation_out_dir = PROJECT_ROOT / "outputs" / "model_results" / f"seed_{seed}" / "permutation_test"
os.makedirs(permutation_out_dir, exist_ok=True)
for cohort_name, importance_data in [("ibdome_CD", all_importance["ibdome_CD"]),
                                      ("ukb_CD", all_importance["ukb_CD"])]:
    result, null_max = permutation_test_consensus(importance_data, top_k=10, n_permutations=10000)

    print(f"\n=== {cohort_name}: significant consensus proteins (p < 0.05) ===")
    print(result[result["fwer_pvalue"] < 0.05])

    result.to_csv(permutation_out_dir / f"consensus_permutation_test.csv")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(null_max, bins=range(0, len(importance_data) + 2), align="left",
            color="lightgray", edgecolor="black", label="null (chance) distribution")
    sig_proteins = result[result["fwer_pvalue"] < 0.05]
    for p in sig_proteins.index:
        ax.axvline(sig_proteins.loc[p, "observed_n_in_top_k"], color="red", linestyle="--", alpha=0.7)
    ax.set_xlabel(f"n models where a protein is in top-{10}")
    ax.set_ylabel("frequency (permutations)")
    ax.set_title(f"{cohort_name}: permutation null vs observed consensus\n(red = significant proteins, p<0.05)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(permutation_out_dir / f"{cohort_name}_consensus_permutation_plot.png", dpi=120, bbox_inches="tight")
    plt.close(fig)