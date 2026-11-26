from ibd.config import PROJECT_ROOT
from ibd.biological_analysis import (volcano_plot, get_significant_proteins,
                                     run_ora, 
                                     run_gsea, gsea_dot_plot, plot_hub_proteins,
                                     volcano_panel, gsea_dot_panel,
                                     get_string_network, network_metrics, plot_ppi_network,
                                     make_hallmark_plot, make_hallmark_panel, make_hallmark_panel_v2,
                                     make_heatmap, 
                                     DATASET_MAP, volcano_panel,
                                     cross_cohort_hallmark, assign_regulation_colour,
                                     consensus_panel, concordance_scatter)
# visualisation function to show all 5 (kmeans + hdbscan for VGAE and ARVGA, DAEGC only has kmeans)
from ibd.cluster_vis import visualise_model_labels, visualise_consensus_labels
from ibd.plotting import set_style, label_venn_regions

import numpy as np
import os
import pandas as pd

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from umap import UMAP

import networkx as nx

import argparse
import subprocess

set_style()

def parse_args():
    parser = argparse.ArgumentParser(description="Run biological analysis on consensus clustering results")
    parser.add_argument('--seed', type=int, default=1, help='Seed for analysis')
    return parser.parse_args()

print(f"Project root: {PROJECT_ROOT}")

MODEL_NAME_MAP = {
    'ae': 'AE',
    'dae': 'DAE',
    'betavae': 'BetaVAE',
    'vgae': 'VGAE',
    'arvga': 'ARVGA',
}

DATASETS = ['ibdome', 'ukb']

DISEASE = 'CD'

LOG2FC_THRESHOLD = 0.5
ADJ_ALPHA = 0.05


def model_visualisation(latent_dir, labels, title, seed, save_dir, figure_name):
    """
    Visualise the latent spaces of different models using UMAP and scatter plots.
    """
    latent_spaces = {}
    for file in os.listdir(latent_dir):
        if file.endswith("_z.npy"):
            model_name = file.split("_z.npy")[0].lower()
            model_name = MODEL_NAME_MAP.get(model_name, model_name)
            latent_space = np.load(os.path.join(latent_dir, file))
            latent_spaces[model_name] = latent_space
            print(f"Loaded {model_name} latent space shape: {latent_space.shape}")

    # value counts of labels
    unique, counts = np.unique(labels, return_counts=True)
    label_counts = dict(zip(unique, counts))
    print(f"Label counts: {label_counts}")

    names = list(latent_spaces.keys())
    # reorder model names to have: AE, DAE, BetaVAE, VGAE, ARVGA
    name_order = ['AE', 'DAE', 'BetaVAE', 'VGAE', 'ARVGA']
    names = [name for name in name_order if name in names]

    if len(names) != 5:
        print(f"Warning: Expected 5 models, but found {len(names)}. Found models: {names}")
    
    fig = plt.figure(figsize=(20, 10))
    gs = gridspec.GridSpec(2, 6, figure=fig)

    slots = [gs[0, 0:2], gs[0, 2:4], gs[0, 4:6], 
             gs[1, 1:3], gs[1, 3:5]]

    # if 'cluster' in title.lower() legend title = "Cluster"
    legend_title = "Cluster" if 'cluster' in title.lower() else "Batch"

    for slot, z in zip(slots, names):
        ax = fig.add_subplot(slot)
        latent_space = latent_spaces[z]
        # UMAP projection
        z_umap = UMAP(n_components=2, random_state=seed, n_jobs=1).fit_transform(latent_space)
        sns.scatterplot(x=z_umap[:, 0], y=z_umap[:, 1], hue=labels.flatten(), palette="Set2", ax=ax)
        ax.set_title(f"{z.upper()}", fontsize=20, fontweight='bold')
        ax.set_xlabel("UMAP 1", fontsize=18)
        ax.set_ylabel("UMAP 2", fontsize=18)
        ax.legend(title=legend_title, loc='best', fontsize=14, title_fontsize=18)

    fig.suptitle(f"{title}", fontsize=24, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"{figure_name}.png"), dpi=300, bbox_inches='tight')
    plt.close()


def main():

    args = parse_args()
    seed = args.seed

    sig_proteins = {}

    gsea_settings = [
        {'min_pathway_size': 10, 'max_pathway_size': 60, 'threshold': 0.05, 'statistic': 'NOM p-val'},
        {'min_pathway_size': 5, 'max_pathway_size': 60, 'threshold': 0.05, 'statistic': 'NOM p-val'}
    ]

    # create table one comparing datasets
    r_script = os.path.join(PROJECT_ROOT, "scripts", "cross_cohort_t1.R")
    subprocess.run(["Rscript", r_script], check=True)
    

    for dataset in DATASETS:
        print(f"Biological analysis for {dataset} with seed {seed}")
        # perform limma
        if dataset == 'ukb':
            r_script = os.path.join(PROJECT_ROOT, "scripts", "ukb_dea.R")
            subprocess.run(["Rscript", r_script, dataset, DISEASE, str(seed)], check=True)
        elif dataset == 'ibdome':
            r_script = os.path.join(PROJECT_ROOT, "scripts", "dea.R")
            subprocess.run(["Rscript", r_script, dataset, DISEASE, str(seed)], check=True)
        elif dataset == 'joint':
            r_script = os.path.join(PROJECT_ROOT, "scripts", "joint_dea.R")
            subprocess.run(["Rscript", r_script, dataset, DISEASE, str(seed)], check=True)

        print(f"Completed DEA for {dataset} | {DISEASE} with seed {seed}")

        print(f"{DATASET_MAP[dataset]} - {DISEASE} Model Results")

        results_dir = PROJECT_ROOT / "outputs" / "model_results" / f"seed_{seed}" / f"{dataset}"
        results_path = os.path.join(results_dir, f"{dataset}_{DISEASE}")

        print(f"Loading {dataset} | {DISEASE} model results from {results_path}")
        labels_csv = os.path.join(results_path, "model_labels.csv")

        # load labels
        labels_df = pd.read_csv(labels_csv)

        consensus_labels = labels_df[["consensus_labels"]].values
        consensus_labels += 1  # shift to start from 1 instead of 0

        # visualise consensus labels
        latent_dir = os.path.join(results_path, "latent_spaces")
        figure_dir = os.path.join(results_path, "figures")
        os.makedirs(figure_dir, exist_ok=True)
        model_visualisation(latent_dir, consensus_labels, 
                            f"{DATASET_MAP[dataset]} {DISEASE} Consensus Label mapped onto Latent Spaces", 
                            seed, save_dir=figure_dir, figure_name=f"{dataset}_{DISEASE}_consensus_clustering")

        # exit(0)  # Exit after plotting UMAPs for testing purposes


        # for ibdome print batch labels 
        if dataset == 'ibdome':
            data_dir = os.path.join(PROJECT_ROOT, "data", dataset, "preprocessed", f"{DISEASE.lower()}")
            metadata_path = os.path.join(data_dir, "metadata.csv")
            metadata = pd.read_csv(metadata_path)
            metadata = metadata[['subject_id', 'dataset']]

            assert set(metadata['subject_id']) == set(labels_df['subject_id']), "Mismatch between metadata and labels_df subject_ids"

            # merge with labels_df
            merged_df = pd.merge(labels_df, metadata, on='subject_id', how='inner')
            batch_labels = merged_df['dataset'].values

            batch_mapping = {
                'ibdome_berlin': 'Berlin',
                'ibdome_erlangen': 'Erlangen'
            }

            batch_labels_mapped = [batch_mapping.get(label, label) for label in batch_labels]

            model_visualisation(latent_dir, np.array(batch_labels_mapped),
                                f"{DATASET_MAP[dataset]} - {DISEASE} Batch Labels",
                                seed, save_dir=figure_dir, figure_name=f"{dataset}_{DISEASE}_batch_labels")

        # limma results
        limma_path = os.path.join(results_path, "r_results/full_limma.csv")
        limma_results = pd.read_csv(limma_path)

        comparisons = limma_results['comparison'].unique()

        # volcano plots
        for comparison in comparisons:
            volcano_plot(limma_results, dataset=dataset, disease=DISEASE,
                        comparison=comparison, log2fc_threshold=LOG2FC_THRESHOLD, alpha=ADJ_ALPHA,
                        save_dir=figure_dir)
            plt.close()

        # ora
        c1_up = get_significant_proteins(limma_results, 
                                        comparison='C1_vs_C2',
                                        direction='up', log2fc_threshold=LOG2FC_THRESHOLD, alpha=ADJ_ALPHA)

        c1_down = get_significant_proteins(limma_results, 
                                        comparison='C1_vs_C2',
                                        direction='down', log2fc_threshold=LOG2FC_THRESHOLD, alpha=ADJ_ALPHA)


        print(f"Significant proteins for {DATASET_MAP[dataset]} - {DISEASE} (C1 vs C2):")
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

        key = f"{DISEASE}_up"
        sig_proteins[key] = c1_proteins

        key = f"{DISEASE}_down"
        sig_proteins[key] = c2_proteins

        out_dir = os.path.join(results_path, "ora_results")
        os.makedirs(out_dir, exist_ok=True)

        # ora
        c1_dir = os.path.join(out_dir, f"C1_up")
        c2_dir = os.path.join(out_dir, f"C1_down")
        os.makedirs(c1_dir, exist_ok=True)
        os.makedirs(c2_dir, exist_ok=True)

        ora_c1 = run_ora(c1_proteins, f'C1_up', out_dir=c1_dir)
        ora_c2 = run_ora(c2_proteins, f'C1_down', out_dir=c2_dir)

        # ora with background
        background_proteins = limma_results['protein'].tolist()
        c1_dir_bg = os.path.join(out_dir, f"C1_up_background")
        c2_dir_bg = os.path.join(out_dir, f"C1_down_background")
        os.makedirs(c1_dir_bg, exist_ok=True)
        os.makedirs(c2_dir_bg, exist_ok=True)

        ora_c1_bg = run_ora(c1_proteins, f'C1_up_background', out_dir=c1_dir_bg, background=background_proteins)
        ora_c2_bg = run_ora(c2_proteins, f'C1_down_background', out_dir=c2_dir_bg, background=background_proteins)

        make_hallmark_plot(dataset=dataset, disease=DISEASE, seed=seed)
        # make_hallmark_panel(dataset=dataset, seed=seed) if len(DISEASEs) > 1 else None
        # make_hallmark_panel_v2(dataset=dataset, seed=seed) if len(DISEASEs) > 1 else None
        
        # gsea
        settings = gsea_settings[['CD', 'UC'].index(DISEASE)]
        for comparison in comparisons:
            gsea_results = run_gsea(dataset=dataset,
                                    disease=DISEASE,
                                    seed=seed,
                                    comparison=comparison,
                                    min_pathway_size=settings['min_pathway_size'],
                                    max_pathway_size=settings['max_pathway_size'])


            gsea_dot_plot(gsea_results, 
                        comparison=comparison,
                        threshold=settings['threshold'],
                        statistic=settings['statistic'],
                        top_n=10,
                        title=f"{DATASET_MAP[dataset]} - {DISEASE} GSEA Dot Plot",
                        dataset=dataset,
                        disease=DISEASE,
                        save_dir = figure_dir)
            plt.close()

            # # hub proteins from gsea pathways
            # plot_hub_proteins(gsea_results,
            #                 direction='up',
            #                 threshold=settings['threshold'],
            #                 statistic=settings['statistic'],
            #                 top_n=5,
            #                 title=f"Hub Proteins for C1 pathways in IBDome {DISEASE}",
            #                 dataset=dataset,
            #                     DISEASE=DISEASE,
            #                     seed=seed,
            #                     save_dir=fig_dir)
            # plt.close()

        # ppi network using STRING database
        # uses proteins with log2FC > 0.5 and adj.P.Val < 0.05 for C1 vs C2 comparison
        scores = [400, 700, 900]
        for score in scores:
            ppi_dir = os.path.join(results_path, "ppi_networks", f"score_{score}")
            os.makedirs(ppi_dir, exist_ok=True)

            edges_c1, prots_c1 = get_string_network(
                c1_proteins,
                f'{DISEASE}_C1_significant',
                score_threshold=score,
                out_dir=ppi_dir
            )

            constrasts = [f'{DISEASE}_C1_significant']

            if c2_proteins:
                edges_c2, prots_c2 = get_string_network(
                    c2_proteins,
                    f'{DISEASE}_C2_significant',
                    score_threshold=score,
                    out_dir=ppi_dir
                )
                constrasts.append(f'{DISEASE}_C2_significant')

            for contrast in constrasts:
                contrast_path = os.path.join(ppi_dir, f"{contrast}.csv")
                if os.path.exists(contrast_path):
                    edges = pd.read_csv(contrast_path)
                    network_metrics(edges, f'{contrast}')

                    edges_dict = {}
                    edges_dict[f"{contrast}"] = edges

                    if edges_dict:
                        fname = os.path.join(ppi_dir, f"{contrast}.png")
                        plot_ppi_network(edges_dict, 
                                        title=f"{DATASET_MAP[dataset]} {DISEASE.upper()} PPI Network - STRING DB (Score > {score})",
                                        fname=fname)

                        edges = edges_dict[f"{contrast}"]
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

                        table_path = os.path.join(ppi_dir, f"{contrast}_degree_table.csv")
                        table.to_csv(table_path, index=False)

                        print(f"Degree table saved to {table_path}")
                else:
                    print(f"No network file found for {DISEASE} {contrast}")


        make_heatmap(dataset=dataset, disease=DISEASE, seed=seed)

        print(f"Analysis completed for {dataset} | {DISEASE} | {seed}")

    # Cross-cohort hallmark analysis
    seed_dir = os.path.join(PROJECT_ROOT, "outputs", "model_results", f"seed_{seed}")

    edges_dict = {}
    score = 700  # Use score 700 for cross-cohort PPI network
    for dataset in DATASETS:
        ppi_dir = os.path.join(seed_dir, dataset, f"{dataset}_{DISEASE}", "ppi_networks", f"score_{score}")
        c1_path = os.path.join(ppi_dir, f"{DISEASE}_C1_significant.csv")
        c2_path = os.path.join(ppi_dir, f"{DISEASE}_C2_significant.csv")

        if os.path.exists(c1_path):
            edges_c1 = pd.read_csv(c1_path)
            edges_dict[f"{dataset}_C1_significant"] = edges_c1
        else:
            print(f"Warning: {c1_path} does not exist. Skipping cross-cohort PPI network plotting.")

        if os.path.exists(c2_path):
            edges_c2 = pd.read_csv(c2_path)
            edges_dict[f"{dataset}_C2_significant"] = edges_c2
        else:
            print(f"Warning: {c2_path} does not exist. Skipping cross-cohort PPI network plotting.")

    fname = os.path.join(seed_dir, f"cross_cohort_{DISEASE}_ppi_network.png")
    plot_ppi_network(edges_dict, 
                    title=f"Cross Cohort {DISEASE.upper()} PPI Network - STRING DB (Score > {score})",
                    fname=fname)

    consensus_panel(datasets=['ibdome', 'ukb'], disease=DISEASE, seed=seed,
    reducer="UMAP", out_dir=seed_dir)
    consensus_panel(datasets=['ibdome', 'ukb'], disease=DISEASE, seed=seed,
    reducer="PCA", out_dir=seed_dir)

    volcano_panel(dataset_list=['ibdome', 'ukb'], disease=DISEASE, seed=seed,
                  log2fc_threshold=0, alpha=ADJ_ALPHA, show_replicated=False)

    volcano_panel(dataset_list=['ibdome', 'ukb'], disease=DISEASE, seed=seed,
                  log2fc_threshold=LOG2FC_THRESHOLD, alpha=ADJ_ALPHA, show_replicated=True)
    
    ibdome_limma = pd.read_csv(os.path.join(PROJECT_ROOT, "outputs", "model_results", f"seed_{seed}", "ibdome", f"ibdome_{DISEASE}", "r_results", "full_limma.csv"))
    ukb_limma = pd.read_csv(os.path.join(PROJECT_ROOT, "outputs", "model_results", f"seed_{seed}", "ukb", f"ukb_{DISEASE}", "r_results", "full_limma.csv")) 

    limma_dict = {
        'ibdome': ibdome_limma,
        'ukb': ukb_limma
    }

    def orientation_check(df1, df2, comparison, log2fc_threshold, alpha):
        s1 = df1[df1['comparison'] == comparison].copy()
        s2 = df2[df2['comparison'] == comparison].copy()
        for name, flip in (('as is', 1), ('UKB flipped', -1)):
            t = s2.copy(); t['logFC'] *= flip
            s1['reg'] = s1.apply(lambda r: assign_regulation_colour(r, log2fc_threshold, alpha), axis=1)
            t['reg'] = t.apply(lambda r: assign_regulation_colour(r, log2fc_threshold, alpha), axis=1)
            m = s1[['protein', 'reg']].merge(t[['protein', 'reg']], on='protein', suffixes=('_1', '_2'))
            m = m[(m['reg_1'] != 'ns') & (m['reg_2'] != 'ns')]
            print(f'{name}: concordant={(m.reg_1 == m.reg_2).sum()}  discordant={(m.reg_1 != m.reg_2).sum()}')

    orientation_check(ibdome_limma, ukb_limma, comparison='C1_vs_C2', log2fc_threshold=LOG2FC_THRESHOLD, alpha=ADJ_ALPHA)


    from scipy.stats import binomtest
    def replication_by_sign(df1, df2, d1, d2, comparison, alpha=0.05):
        a = df1[df1['comparison'] == comparison].set_index('protein')
        b = df2[df2['comparison'] == comparison].set_index('protein')
        j = a.join(b, lsuffix='_1', rsuffix='_2', how='inner')
        for disc, rep, s_disc, s_rep in ((d1, d2, '_1', '_2'), (d2, d1, '_2', '_1')):
            hits = j[j[f'adj.P.Val{s_disc}'] < alpha]
            same = int((np.sign(hits[f'logFC{s_disc}']) == np.sign(hits[f'logFC{s_rep}'])).sum())
            n = len(hits)
            p = binomtest(same, n, 0.5).pvalue if n else np.nan
            print(f'significant in {disc} -> direction in {rep}: same sign {same}/{n} (flipped would be {n - same}/{n}), binomial p={p:.3g}')
            print(hits[[f'logFC{s_disc}', f'logFC{s_rep}', f'adj.P.Val{s_disc}', f'adj.P.Val{s_rep}']].round(3).to_string())

    replication_by_sign(ibdome_limma, ukb_limma, d1='ibdome', d2='ukb', comparison='C1_vs_C2', alpha=ADJ_ALPHA)

    fig, ax = plt.subplots(figsize=(8, 8))
    concordance_scatter(limma_dict, 'ibdome', 'ukb', log2fc_threshold=0, ax=ax)
    fig.suptitle(f"Cross-cohort {DISEASE} Concordance Scatter Plot", fontsize=20, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(seed_dir, f'cross_cohort_fc_scatter.png'), dpi=300, bbox_inches='tight')
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 8))
    concordance_scatter(limma_dict, 'ibdome', 'ukb', log2fc_threshold=LOG2FC_THRESHOLD, ax=ax)
    fig.suptitle(f"Cross-cohort {DISEASE} Concordance Scatter Plot", fontsize=20, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(seed_dir, f'cross_cohort_fc_scatter_thresholded.png'), dpi=300, bbox_inches='tight')
    plt.close()

    cross_cohort_hallmark(limma_dict, disease=DISEASE, seeds=seed, out_dir=seed_dir)
    # ora with background
    cross_cohort_hallmark(limma_dict, disease=DISEASE, seeds=seed, background=True, out_dir=seed_dir)

    # for only seed 1 as ukb c2 has no proteins - venn diagram of significant proteins for UKB c1, IBDome c1 and IBDome c2
    if seed == 1:
        ibdome_c1 = get_significant_proteins(ibdome_limma, comparison='C1_vs_C2', direction='up', log2fc_threshold=LOG2FC_THRESHOLD, alpha=ADJ_ALPHA)['protein'].tolist()
        ibdome_c2 = get_significant_proteins(ibdome_limma, comparison='C1_vs_C2', direction='down', log2fc_threshold=LOG2FC_THRESHOLD, alpha=ADJ_ALPHA)['protein'].tolist()
        ukb_c1 = get_significant_proteins(ukb_limma, comparison='C1_vs_C2', direction='up', log2fc_threshold=LOG2FC_THRESHOLD, alpha=ADJ_ALPHA)['protein'].tolist()

        from matplotlib_venn import venn3
        plt.figure(figsize=(8, 8))
        v = venn3([set(ibdome_c1), set(ibdome_c2), set(ukb_c1)],
              set_labels=('IBDome C1', 'IBDome C2', 'UK Biobank C1'),
              set_colors=('skyblue', 'lightgreen', 'salmon'),
              alpha=0.7)
        label_venn_regions(v,
                           [set(ibdome_c1), set(ibdome_c2), set(ukb_c1)],
                           region_ids=['100', '010', '001', '110', '101', '011', '111'],
                           font_size=12)
        plt.title(f"Upregulated Proteins for {DISEASE} cohorts", fontsize=16, fontweight='bold')
        plt.savefig(os.path.join(seed_dir, f'cross_cohort_significant_proteins_venn.png'), dpi=300, bbox_inches='tight')
        plt.close()

    print(f"Cross-cohort Analysis completed for {DISEASE} | {seed}")


if __name__ == "__main__":
    main()