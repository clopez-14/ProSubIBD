from ibd.config import PROJECT_ROOT
from ibd.biological_analysis import (volcano_plot, get_significant_proteins,
                                     run_ora, 
                                     run_gsea, gsea_dot_plot, plot_hub_proteins,
                                     volcano_panel, gsea_dot_panel,
                                     get_string_network, network_metrics, plot_ppi_network,
                                     make_hallmark_plot, make_hallmark_panel, make_hallmark_panel_v2,
                                     make_heatmap)
# visualisation function to show all 5 (kmeans + hdbscan for VGAE and ARVGA, DAEGC only has kmeans)
from ibd.cluster_vis import visualise_model_labels, visualise_consensus_labels
from ibd.plotting import set_style, label_venn_regions

from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import numpy as np
import os
import pandas as pd

from matplotlib_venn import venn2
import matplotlib.pyplot as plt
import seaborn as sns
from umap import UMAP

import networkx as nx

import argparse
import subprocess

set_style()

def parse_args():
    parser = argparse.ArgumentParser(description="Run biological analysis on consensus clustering results")
    parser.add_argument('--seed', type=int, default=42, help='Seed for analysis')
    parser.add_argument('--dataset', type=str, default='joint', choices=['ukb', 'ibdome', 'joint'], help='Dataset to analyze')
    return parser.parse_args()

print(f"Project root: {PROJECT_ROOT}")


def main():

    args = parse_args()

    seed = args.seed
    dataset = args.dataset

    print(f"Biological analysis for {dataset} with seed {seed}")

    dataset_map = {
        'ibdome': 'IBDome',
        'ukb': 'UK Biobank',
        'joint': 'Joint (IBDome + UK Biobank)'
    }

    log2fc_threshold = 0.5
    alpha = 0.05

    sig_proteins = {}

    gsea_settings = [
        {'min_pathway_size': 10, 'max_pathway_size': 60, 'threshold': 0.05, 'statistic': 'FDR q-val'},
        {'min_pathway_size': 5, 'max_pathway_size': 60, 'threshold': 0.05, 'statistic': 'NOM p-val'}
    ]

    for disease in ['CD', 'UC']:
        # perform limma
        if dataset == 'ukb':
            r_script = os.path.join(PROJECT_ROOT, "scripts", "ukb_dea.R")
            subprocess.run(["Rscript", r_script, dataset, disease, str(seed)], check=True)
        elif dataset == 'ibdome':
            r_script = os.path.join(PROJECT_ROOT, "scripts", "dea.R")
            subprocess.run(["Rscript", r_script, dataset, disease, str(seed)], check=True)
        elif dataset == 'joint':
            r_script = os.path.join(PROJECT_ROOT, "scripts", "joint_dea.R")
            subprocess.run(["Rscript", r_script, dataset, disease, str(seed)], check=True)

        print(f"Completed DEA for {dataset} | {disease} with seed {seed}")

        print(f"{dataset_map[dataset]} - {disease} Model Results")

        results_dir = PROJECT_ROOT / "outputs" / "model_results" / f"seed_{seed}" / f"{dataset}"
        results_path = os.path.join(results_dir, f"{dataset}_{disease}")

        print(f"Loading {dataset} | {disease} model results from {results_path}")
        labels_csv = os.path.join(results_path, "model_labels.csv")

        # load labels
        labels_df = pd.read_csv(labels_csv)

        consensus_labels = labels_df[["consensus_labels"]].values
        consensus_labels += 1  # shift to start from 1 instead of 0

        # get all latent spaces from _z.npy files
        latent_spaces = {}
        latent_dir = os.path.join(results_path, "latent_spaces")
        for file in os.listdir(latent_dir):
            if file.endswith("_z.npy"):
                model_name = file.split("_z.npy")[0]
                latent_space = np.load(os.path.join(latent_dir, file))
                latent_spaces[model_name] = latent_space
                print(f"Loaded {model_name} latent space shape: {latent_space.shape}")

        print(f"Consensus Value Counts: {labels_df[['consensus_labels']].value_counts()}")

        # 3 columns, 2 rows
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        ax = axes.flatten()
        for i, z in enumerate(latent_spaces.keys()):
            latent_space = latent_spaces[z]
            labels = consensus_labels
            # UMAP projection
            z_umap = UMAP(n_components=2, random_state=seed, n_jobs=1).fit_transform(latent_space)
            sns.scatterplot(x=z_umap[:, 0], y=z_umap[:, 1], hue=labels.flatten(), palette="Set2", ax=ax[i])
            ax[i].set_title(f"{z.upper()}", fontsize=14, fontweight='bold')
            ax[i].set_xlabel("UMAP 1")
            ax[i].set_ylabel("UMAP 2")
            ax[i].legend(title="Cluster", loc='best', fontsize=10, title_fontsize=12)

        fig.suptitle(f"{dataset_map[dataset]} - {disease} Consensus Clustering UMAP Projection", fontsize=16, fontweight='bold')
        fig_dir = os.path.join(results_path, "figures")
        os.makedirs(fig_dir, exist_ok=True)
        fig_path = os.path.join(fig_dir, f"consensus_clustering_umap.png")
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close(fig)

        # exit(0)  # Exit after plotting UMAPs for testing purposes

        # limma results
        limma_path = os.path.join(results_path, "r_results/full_limma.csv")
        limma_results = pd.read_csv(limma_path)

        comparisons = limma_results['comparison'].unique()

        # volcano plots
        for comparison in comparisons:
            volcano_plot(limma_results, dataset=dataset, disease=disease,
                        comparison=comparison, log2fc_threshold=log2fc_threshold, alpha=alpha,
                        save_dir=fig_dir)
            plt.close()

        # ora
        c1_up = get_significant_proteins(limma_results, 
                                        comparison='C1_vs_C2',
                                        direction='up', log2fc_threshold=log2fc_threshold, alpha=alpha)

        c1_down = get_significant_proteins(limma_results, 
                                        comparison='C1_vs_C2',
                                        direction='down', log2fc_threshold=log2fc_threshold, alpha=alpha)


        print(f"Significant proteins for {dataset_map[dataset]} - {disease} (C1 vs C2):")
        if len(c1_up) > 0:
            print(f"Upregulated: {len(c1_up)} proteins")
            print(c1_up.sort_values(by='adj.P.Val')[['protein', 'logFC', 'adj.P.Val']].head(10))
        else:
            print("No significant upregulated proteins found.")

        if len(c1_down) > 0:
            print(f"Downregulated: {len(c1_down)} proteins")
            print(c1_down.sort_values(by='adj.P.Val')[['protein', 'logFC', 'adj.P.Val']].head(10))
        else:
            print("No significant downregulated proteins found.")
            low_expression_proteins = limma_results[limma_results['logFC'] < 0]
            print(f"\nLow expression proteins (logFC < 0): {len(low_expression_proteins)}")
            print(limma_results[limma_results['logFC'] < 0].sort_values(by='adj.P.Val')[['protein', 'logFC', 'adj.P.Val']].head(10))

        c1_proteins = c1_up['protein'].tolist()
        c2_proteins = c1_down['protein'].tolist()

        key = f"{disease}_up"
        sig_proteins[key] = c1_proteins

        key = f"{disease}_down"
        sig_proteins[key] = c2_proteins

        out_dir = os.path.join(results_path, "ora_results")
        os.makedirs(out_dir, exist_ok=True)

        # ora
        ora_c1 = run_ora(c1_proteins, f'{disease}_C1_up', out_dir=out_dir)
        ora_c2 = run_ora(c2_proteins, f'{disease}_C2_down', out_dir=out_dir)

        make_hallmark_plot(dataset=dataset, disease=disease, seed=seed)
        make_hallmark_panel(dataset=dataset, seed=seed)
        make_hallmark_panel_v2(dataset=dataset, seed=seed)
        
        # gsea
        settings = gsea_settings[['CD', 'UC'].index(disease)]
        for comparison in comparisons:
            gsea_results = run_gsea(dataset=dataset,
                                    disease=disease,
                                    seed=seed,
                                    comparison=comparison,
                                    min_pathway_size=settings['min_pathway_size'],
                                    max_pathway_size=settings['max_pathway_size'])


            gsea_dot_plot(gsea_results, 
                        comparison=comparison,
                        threshold=settings['threshold'],
                        statistic=settings['statistic'],
                        top_n=10,
                        title=f"{dataset_map[dataset]} - {disease} GSEA Dot Plot",
                        dataset=dataset,
                        disease=disease,
                        save_dir = fig_dir)
            plt.close()

            # # hub proteins from gsea pathways
            # plot_hub_proteins(gsea_results,
            #                 direction='up',
            #                 threshold=settings['threshold'],
            #                 statistic=settings['statistic'],
            #                 top_n=5,
            #                 title=f"Hub Proteins for C1 pathways in IBDome {disease}",
            #                 dataset=dataset,
            #                     disease=disease,
            #                     seed=seed,
            #                     save_dir=fig_dir)
            # plt.close()

        # ppi network using STRING database
        ppi_dir = os.path.join(results_path, "ppi_networks")
        os.makedirs(ppi_dir, exist_ok=True)

        # c1 markers
        edges_c1, prots_c1 = get_string_network(
            c1_proteins,
            f'{disease}_C1_all_sig',
            score_threshold=400,
            out_dir=ppi_dir
        )

        # if c2_proteins:
        #     edges_c2, prots_c2 = get_string_network(
        #         c2_proteins,
        #         f'{disease}_C2_all_sig',
        #         score_threshold=400,
        #         out_dir=ppi_dir
        #     )
        
        contrast = 'C1_all_sig'
        contrast_path = os.path.join(ppi_dir, f"{disease}_{contrast}.csv")

        if os.path.exists(contrast_path):
            edges = pd.read_csv(contrast_path)
            network_metrics(edges, f'{disease}_{contrast}')

            edges_dict = {}
            edges_dict[f"{disease.upper()}_{contrast}"] = edges

            if edges_dict:
                fname = os.path.join(ppi_dir, f"{disease}_{contrast}.png")
                plot_ppi_network(edges_dict, 
                                title=f"{disease.upper()} PPI Network - STRING DB (Score > 400)",
                                fname=fname)

                edges = edges_dict[f"{disease.upper()}_{contrast}"]
                G = nx.Graph()
                for _, row in edges.iterrows():
                    G.add_edge(row['preferredName_A'], row['preferredName_B'], weight=row['score'])

                degree_dict = dict(G.degree())
                neighbours = {
                    n: list(G.neighbors(n)) for n in G.nodes()
                }

                table = pd.DataFrame({
                    'protein': list(degree_dict.keys()),
                    'degree': list(degree_dict.values()),
                    'neighbours': [', '.join(neighbours[n]) for n in neighbours.keys()]
                }).sort_values(by='degree', ascending=False)

                table_path = os.path.join(ppi_dir, f"{disease}_{contrast}_degree_table.csv")
                table.to_csv(table_path, index=False)

                print(f"Degree table saved to {table_path}")
        else:
            print(f"No network file found for {disease} {contrast}")



        make_heatmap(dataset=dataset, disease=disease, seed=seed)


    """
    Cross-disease Analysis - CD vs UC
    """
    # cross disease comparison of significant proteins
    overlap_up = set(sig_proteins['CD_up']).intersection(set(sig_proteins['UC_up']))
    overlap_down = set(sig_proteins['CD_down']).intersection(set(sig_proteins['UC_down']))
    print(f"Overlap of upregulated proteins between CD and UC: {len(overlap_up)}")
    if len(overlap_up) > 0:
        print(f"Overlapping upregulated proteins: {overlap_up}")

    print(f"Overlap of downregulated proteins between CD and UC: {len(overlap_down)}")
    if len(overlap_down) > 0:
        print(f"Overlapping downregulated proteins: {overlap_down}")

    cd_only = set(sig_proteins['CD_up']).difference(set(sig_proteins['UC_up']))
    uc_only = set(sig_proteins['UC_up']).difference(set(sig_proteins['CD_up']))

    if len(cd_only) > 0:
        print(f"Proteins upregulated only in CD: {len(cd_only)}")
        print(cd_only)
    if len(uc_only) > 0:
        print(f"Proteins upregulated only in UC: {len(uc_only)}")
        print(uc_only)

    plt.figure(figsize=(8, 6))
    v = venn2([set(sig_proteins['CD_up']), set(sig_proteins['UC_up'])], set_labels=('CD Upregulated', 'UC Upregulated'))
    label_venn_regions(v, [set(sig_proteins['CD_up']), set(sig_proteins['UC_up'])], ['10', '01', '11'], font_size=8)
    plt.title('Overlap of Upregulated Proteins between CD and UC', fontsize=16, fontweight='bold')
    plt.tight_layout()
    fig_path = os.path.join(PROJECT_ROOT, "outputs", "model_results", f"seed_{seed}", f"{dataset}", f"overlap_upregulated_proteins_venn.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()


    # panel figures
    volcano_panel(dataset, ['CD', 'UC'], seed, log2fc_threshold=0.5, alpha=0.05)

    gsea_dot_panel(dataset, ['CD', 'UC'], seed, gsea_settings, top_n=10)

    print(F"Biological analysis completed for {dataset} | {seed}")

if __name__ == "__main__":
    main()