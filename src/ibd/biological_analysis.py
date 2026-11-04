from ibd.config import set_seed, PROJECT_ROOT, IBDOME92_TO_HGNC

import gseapy as gp

import pandas as pd
import numpy as np

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches
from matplotlib.patches import Ellipse

import seaborn as sns
import networkx as nx

from adjustText import adjust_text
import os
import json
import time
import requests


from scipy.stats import spearmanr
from scipy.stats import chi2

from umap import UMAP
from sklearn.decomposition import PCA

set_seed()

DATABASES = {
    'Reactome_2022': 'Reactome',
    'GO_Biological_Process_2023': 'GO_BP',
    'KEGG_2021_Human': 'KEGG',
    'MSigDB_Hallmark_2020': 'Hallmark'
}

PALETTE = {0:'#2E7D5B', 1:'#D97B2E'}

DATASET_MAP = {
    "ukb": "UK Biobank",
    "ibdome": "IBDome",
    "joint": "Joint (IBDome + UK Biobank)"
}

def format_terms(terms: pd.Series) -> pd.Series:
    """
    Format the terms in the GSEA or ORA results for better readability.

    Parameters
    ----------
    terms : pd.Series
        Series containing the terms to format.

    Returns
    -------
    pd.Series
        Series with formatted terms.
    """
    # Only take after '__'
    formatted_terms = terms.apply(lambda x: x.split('__')[-1] if '__' in x else x)

    # Remove (GO:...) or R-HSA... after the term
    formatted_terms = formatted_terms.apply(lambda x: x.split('R-HSA')[0].strip() if 'R-HSA' in x else x)
    formatted_terms = formatted_terms.apply(lambda x: x.split('(GO:')[0].strip() if '(GO:' in x else x)
    
    return formatted_terms

def get_significant_proteins(limma_df, comparison, direction='up', log2fc_threshold=0.5, alpha=0.05):
    subset = limma_df[limma_df['comparison'] == comparison].copy()
    if direction == 'up':
        significant_proteins = subset[(subset['adj.P.Val'] < alpha) & (subset['logFC'] > log2fc_threshold)]
    elif direction == 'down':
        significant_proteins = subset[(subset['adj.P.Val'] < alpha) & (subset['logFC'] < -log2fc_threshold)]
    else:
        raise ValueError("Direction must be either 'up' or 'down'")

    sorted_sig = significant_proteins.sort_values(by='logFC', ascending=False)
    return sorted_sig[['protein', 'logFC', 'adj.P.Val']]

def assign_regulation_colour(row, log2fc_threshold: float, alpha: float):
    if row['adj.P.Val'] < alpha and row['logFC'] > log2fc_threshold:
        return 'up'
    elif row['adj.P.Val'] < alpha and row['logFC'] < -log2fc_threshold:
        return 'down'
    return 'ns'

REP_COLOUR = '#2CA02C'   # green for "significant in both"

def replicated_proteins(limma_by_ds, comparison, log2fc_threshold, alpha):
    """
    limma_by_ds : {dataset: limma dataframe}  (exactly 2 datasets)
    Returns (replicated protein set, spearman r, aligned limma dict)
    """
    (d1, df1), (d2, df2) = list(limma_by_ds.items())
    s1 = df1[df1['comparison'] == comparison].copy()
    s2 = df2[df2['comparison'] == comparison].copy()

    shared = s1.merge(s2, on='protein', suffixes=('_1', '_2'))
    r, _ = spearmanr(shared['logFC_1'], shared['logFC_2'])
    flipped = r < 0
    if flipped:
        print(f'logFC of {d1} and {d2} are negatively correlated (r={r:.2f}); '
              f'flipping the sign of {d2} so C1/C2 are aligned')
        df2 = df2.copy()
        df2.loc[df2['comparison'] == comparison, 'logFC'] *= -1
        s2 = df2[df2['comparison'] == comparison].copy()
        r = -r

    s1['reg'] = s1.apply(lambda row: assign_regulation_colour(row, log2fc_threshold, alpha), axis=1)
    s2['reg'] = s2.apply(lambda row: assign_regulation_colour(row, log2fc_threshold, alpha), axis=1)
    m = s1[['protein', 'reg']].merge(s2[['protein', 'reg']], on='protein', suffixes=('_1', '_2'))
    both = m[(m['reg_1'] != 'ns') & (m['reg_1'] == m['reg_2'])]
    return set(both['protein']), r, {d1: df1, d2: df2}

def volcano_plot(limma_results, dataset, disease, comparison,log2fc_threshold: float, alpha: float, save_dir: str = None, replicated=None, ax=None):
    """
    Create a volcano plot for the given limma results, dataset, disease, and comparison.
    """
    regulation_map = {
    'up': 'Upregulated',
    'down': 'Downregulated',
    'ns': 'Not Significant'
    }

    colour_map = {
        'up': 'red',
        'down': 'blue',
        'ns': 'grey'
    }

    comparison_map = {
        'C1_vs_C2': 'C1 vs C2',
        'C1_vs_C3': 'C1 vs C3',
        'C2_vs_C3': 'C2 vs C3'
    }

    subset = limma_results[limma_results['comparison'] == comparison].copy()
    subset['regulation'] = subset.apply(lambda row: assign_regulation_colour(row, log2fc_threshold, alpha), axis=1)
    subset['color'] = subset['regulation'].map(colour_map)
    subset['replicated'] = subset['protein'].isin(replicated) if replicated is not None else False
    subset['log10_adj_pval'] = -np.log10(subset['adj.P.Val'].clip(lower=1e-300))  # Avoid -inf for log10(0

    if ax is None:
        fig, axes = plt.subplots(figsize=(8, 6))
    else:
        axes = ax

    for group, colour in colour_map.items():
        g = subset[(subset['regulation'] == group) & ~subset['replicated']]
        axes.scatter(g['logFC'], g['log10_adj_pval'], color=colour, alpha=1, s=20)
    rep = subset[subset['replicated']]
    if not rep.empty:
        axes.scatter(rep['logFC'], rep['log10_adj_pval'], color=REP_COLOUR,
                    edgecolor='black', linewidth=0.8, s=45, zorder=3)
        
    # label top n significant up and down
    top_n = 5
    for direction in ['up', 'down']:
        pool = subset[subset['replicated']] if replicated is not None else subset
        if direction == 'up':
            pool = subset[subset['replicated']] if replicated is not None else subset
            top_subset = (pool[pool['regulation'] == direction]
                          .sort_values(by='logFC', ascending=False)
                          .head(top_n))

        else:
            top_subset = (pool[pool['regulation'] == direction]
                          .sort_values(by='logFC', ascending=True)
                            .head(top_n))
        if not top_subset.empty:
            texts = []
            for _, row in top_subset.iterrows():
                texts.append(axes.text(row['logFC'], 
                                      row['log10_adj_pval'], 
                                      row['protein'], 
                                      fontsize=18,
                                      fontweight='bold',
                                      bbox = dict(
                                          boxstyle="round,pad=0.3",
                                          facecolor="white",
                                          edgecolor='none',
                                          alpha=0.0,
                                      )))
                
            adjust_text(texts,
                         ax=axes, 
                         arrowprops=dict(arrowstyle='-', color='black', lw=1),
                         expand_points=(4, 4), # push labels away from points
                         expand_text=(4, 4), # push labels away from each other
                         fore_points=(0.5, 0.8), # stronger repulsion from points
                         force_text=(1, 1) # moderate repulsion from other texts
            )

    # threshold lines
    axes.axvline(x=log2fc_threshold, color='black', linestyle='--', lw=1)
    axes.axvline(x=-log2fc_threshold, color='black', linestyle='--', lw=1)
    axes.axhline(y=-np.log10(alpha), color='black', linestyle='--', lw=1)

    # counts centered in the plot
    up_count = (subset['regulation'] == 'up').sum()
    down_count = (subset['regulation'] == 'down').sum()
    if up_count > 0:
        axes.text(0, -np.log10(alpha) + 0.5, f"Up: {up_count}", fontsize=18, ha='center', color='red')
    if down_count > 0:
        axes.text(0, -np.log10(alpha) + 5, f"Down: {down_count}", fontsize=18, ha='center', color='blue')
    
    axes.set_title(f"Volcano Plot for {DATASET_MAP[dataset]} - {disease} {comparison_map[comparison]}", fontsize=20, fontweight='bold')
    axes.set_xlabel("Log2 Fold Change", fontsize=20)
    axes.set_ylabel("-Log10 Adjusted P-Value", fontsize=20)

    axes.tick_params(axis='both', labelsize=16)

    pathches = [mpatches.Patch(color=colour_map[group], label=regulation_map[group]) for group in colour_map]

    if replicated is not None and not subset[subset['replicated']].empty:
        pathches.append(mpatches.Patch(color=REP_COLOUR, label='Replicated', edgecolor='black', linewidth=0.8))

    axes.legend(handles=pathches, 
                loc = 'best',
                fontsize=14, title="Regulation", 
                title_fontsize=15
               )
    
    if save_dir:
        # pdfs_dir = os.path.join(save_dir, "pdfs")
        # os.makedirs(pdfs_dir, exist_ok=True)
        # plt.savefig(os.path.join(pdfs_dir, f"{dataset}_{disease}_{comparison}_volcano_plot.pdf"), 
        #             bbox_inches='tight', 
        #             facecolor='white',
        #             backend='pdf')
        
        # pngs_dir = os.path.join(save_dir, "pngs")
        # os.makedirs(pngs_dir, exist_ok=True)
        plt.savefig(os.path.join(save_dir, f"{dataset}_{disease}_{comparison}_volcano_plot.png"), 
                    dpi=300)



def run_gsea(dataset: str,
             disease: str,
             seed: int,
             comparison: str,
             min_pathway_size: int,
             max_pathway_size: int):
    """
    Run GSEA preranked analysis on the limma results for a given dataset, disease, and comparison.
    """
    
    print(f"Running GSEA for {comparison} with min_pathway_size={min_pathway_size} and max_pathway_size={max_pathway_size}")
    dir = str(PROJECT_ROOT) + f"/outputs/model_results/seed_{seed}/{dataset}/{dataset}_{disease}/"
    file_path = f"r_results/full_limma.csv"
    file_path = os.path.join(dir, file_path)
    print(f"Loading limma results for {dataset} {disease} from {file_path}")
    limma_results = pd.read_csv(file_path)

    subset = limma_results[limma_results['comparison'] == comparison].copy()

    # map protein names to HGNC symbols for GSEA
    if dataset == 'ibdome':
        subset['protein'] = [IBDOME92_TO_HGNC.get(p, p) for p in subset['protein']]

    # create ranked list
    print(f"Creating ranked list for {comparison}")
    subset['rank_metric'] = (
        subset['logFC'].apply(lambda x: np.sign(x)) * (
        subset['P.Value'].apply(lambda p: -np.log10(p + 1e-300)))
    )

    ranked = (subset[['protein', 'rank_metric']]
        .sort_values(by='rank_metric', ascending=False)
        .set_index('protein')["rank_metric"]
    )

    out_dir = os.path.join(dir, f"gsea_results/{comparison}/")
    os.makedirs(out_dir, exist_ok=True)

    gene_set_dir = PROJECT_ROOT / 'gene_sets'
    gene_sets = [os.path.join(gene_set_dir, f"{db_name}.gmt") for db_name in DATABASES.keys()]

    print(f"Running preranked GSEA")
    gsea_results = gp.prerank(rnk=ranked,
                              gene_sets=gene_sets,
                              min_size=min_pathway_size,
                              max_size=max_pathway_size,
                              permutation_num=10000, # 10,000 permutations for more robust results
                                seed=seed,
                              outdir=None) # only save below

    # save results to csv
    gsea_results.res2d.to_csv(os.path.join(out_dir, f"gsea_results.csv"), index=False)

    return gsea_results

def clean_terms (terms: pd.Series) -> str:
    """
    Clean up pathway names: keep between __ and '(G0:' R-HSA-
    """
    # take after last __ 
    formatted_terms = terms.apply(lambda x: x.split('__')[-1].split('(')[0].strip())

    # take before (G0:
    formatted_terms = formatted_terms.str.replace(r'\(G0:.*?\)', '', regex=True)
    # take before R-HSA
    formatted_terms = formatted_terms.str.replace(r'R-HSA-.*', '', regex=True)

    return formatted_terms

def gsea_dot_plot(
        gsea_results,
        comparison: str,
        threshold: float = 0.05,
        statistic: str = 'FDR q-val',
        top_n: int = 10,
        title: str = "GSEA Dot Plot",
        dataset: str = None,
        disease: str = None,
        save_dir: str = None,
        ax=None
):
    """
    Dot plot for GSEA prerank results
    """

    if statistic not in ['FDR q-val', 'NOM p-val']:
        raise ValueError("Statistic must be either 'FDR q-val' or 'NOM p-val'")

    df = gsea_results.res2d.copy()

    # keep only significant pathways
    df = df[df[statistic] < threshold]

    if df.empty:
        print(f"No significant pathways found for {comparison} with {statistic} < {threshold}")
        return
    
    print(f"Found {len(df)} significant pathways for {comparison} with {statistic} < {threshold}")

    # pathways which are exploratory (NOM p-val < 0.05 but FDR q-val > 0.05) are marked with asterisk
    df['exploratory'] = (df['NOM p-val'] < threshold) & (df['FDR q-val'] >= 0.05)
    
    # clean up pathway names: keep between __ and (G0:, R-HSA
    df['Term_clean'] = clean_terms(df['Term'])

    # add asterisk to exploratory pathways
    df.loc[df['exploratory'], 'Term_clean'] = df.loc[df['exploratory'], 'Term_clean'] + '*'

    # add tag % and gene % to this column
    df['Term_clean'] = df['Term_clean'] + '\n(' + df['Tag %'].astype(str) + ', ' + df['Gene %'].astype(str) + ')'

    # leading edge count
    df['n_leading'] = df['Lead_genes'].apply(lambda x: len(x.split(';')) if pd.notna(x) else 0)

    # select top n pathways by NES
    df = (df.assign(abs_NES=df['NES'].abs())
          .sort_values(by='abs_NES', ascending=False)
            .head(top_n)
            .sort_values(by='NES', ascending=True))  # sort for plot - lowest NES at bottom

    # colour by log10(FDR q-val)
    df['log10_statistic'] = -np.log10(df[statistic].clip(lower=1e-300))  # avoid -inf for log10(0)

    # plot
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))

    # normalise dot size - sacle by leading edge count
    size_min , size_max = 50, 300
    n_leading_min, n_leading_max = df['n_leading'].min(), df['n_leading'].max()

    if n_leading_max > n_leading_min:
        sizes = size_min + (df['n_leading'] - n_leading_min) / (n_leading_max - n_leading_min) * (size_max - size_min)
    else:
        sizes = pd.Series([size_min] * len(df))

    # colour map - sequential from blue (low) to red (high)
    cmap = plt.get_cmap('RdYlBu_r')

    scatter = ax.scatter(
        x = df['NES'],
        y = range(len(df)),
        c = df['log10_statistic'],
        s = sizes,
        cmap = cmap,
        vmin = 0,
        vmax = df['log10_statistic'].max(),
        alpha = 0.7
    )

    # vertical line at NES=0
    if df['NES'].min() < 0 and df['NES'].max() > 0:
        ax.axvline(x=0, color='black', linestyle='--', lw=1)

    # y-axis = pathway names
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df['Term_clean'], fontsize=16)

    ax.tick_params(axis='x', labelsize=16)

    # axis labels
    ax.set_xlabel("Normalized Enrichment Score (NES)", fontsize=18)
    ax.set_ylabel("Pathway (Tag Fraction, Gene %)", fontsize=18)
    ax.set_title(
        f"{title}",
        fontsize=24, fontweight='bold'
    )

    # colourbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label(f"-Log10({statistic})", fontsize=16)
    cbar.ax.tick_params(labelsize=14)

    # size legend

    # up/down arrows for NES
    x_min = df['NES'].min()
    x_max = df['NES'].max()
    y_top = len(df) - 0.5

    if save_dir:
        # pdfs_dir = os.path.join(save_dir, "pdfs")
        # os.makedirs(pdfs_dir, exist_ok=True)
        # plt.savefig(os.path.join(pdfs_dir, f"{dataset}_{disease}_{comparison}_gsea_dot_plot.pdf"), 
        #             bbox_inches='tight', 
        #             facecolor='white',
        #             backend='pdf')
        
        # pngs_dir = os.path.join(save_dir, "pngs")
        # os.makedirs(pngs_dir, exist_ok=True)
        plt.savefig(os.path.join(save_dir, f"{dataset}_{disease}_{comparison}_gsea_dot_plot.png"), 
                    dpi=300,
                    bbox_inches='tight',
                    facecolor='white')


def plot_hub_proteins(gsea_results, direction, threshold, statistic, top_n, title, dataset, disease, seed,save_dir):
    """
    Construct a co-pathway network from enriched/exploratory pathways found using GSEA results.

    Show top 20 protens by degree in the largest connected component of the network.

    Top 5 proteins are hub proteins, and are labelled with their degree in the network.
    """
    if statistic not in ['NOM p-val', 'FDR q-val']:
        raise ValueError("statistic must be 'NOM p-val' or 'FDR q-val'")
    gsea_results_df = gsea_results.res2d

    filtered = gsea_results_df[gsea_results_df[statistic] < threshold]

    if direction == "up":
        filtered = filtered[filtered['NES'] > 0]
    elif direction == "down":
        filtered = filtered[filtered['NES'] < 0]
    else:
        raise ValueError("direction must be 'up' or 'down'")
    
    filtered = filtered.sort_values(by=statistic, ascending=True).head(top_n)
    if filtered.empty:
        print(f"No significant pathways found for {dataset} {disease} with {statistic} < {threshold} and direction '{direction}'")
        return

    print(f"Top {top_n} pathways for {dataset} {disease} with {statistic} < {threshold} and direction '{direction}':")
    print(filtered)

    # build graph 
    nodes, edges = set(), set()
    for pathway in filtered.index:
        proteins = filtered.loc[pathway, 'Lead_genes'].split(';')
        nodes.update(proteins)
        for i, p1 in enumerate(proteins):
            for p2 in proteins[i+1:]: # avoid self-loop and duplicate edges
                edges.add((p1, p2))
    
    G = nx.Graph()
    G.add_nodes_from(nodes)
    G.add_edges_from(edges)

    # print min and max degree
    degrees = dict(G.degree())
    min_degree = min(degrees.values())
    max_degree = max(degrees.values())
    print(f"Network: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges, min degree: {min_degree}, max degree: {max_degree}")
    
    connected_components = list(nx.connected_components(G))
    print(f"\nNumber of connected components: {len(connected_components)}")

    # take the largest connected component
    largest_cc = max(connected_components, key=len)
    G = G.subgraph(largest_cc).copy()
    print(f"Network: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    degrees = dict(G.degree())
    sorted_degree = sorted(degrees.items(), key=lambda x: x[1], reverse=True)
    top_20_hub_proteins = [node for node, degree in sorted_degree[:20]]

    H = G.subgraph(top_20_hub_proteins).copy() # for plotting only the top 20 hub proteins

    # layout
    pos = nx.spring_layout(H, seed=seed, k=2.5, iterations=150)

    # degree-scaled node sizes
    degrees = dict(H.degree())

    deg_min = min(degrees.values())
    deg_max = max(degrees.values())

    def normalize_degree(d, min_size=1000, max_size=2500):
        if deg_max == deg_min:
            return (min_size + max_size) / 2
        return min_size + (d - deg_min) / (deg_max - deg_min) * (max_size - min_size)

    node_sizes = [normalize_degree(degrees[node]) for node in H.nodes()]

    # top n hub proteins by degree from original graph
    degrees = dict(G.degree())
    sorted_degree = sorted(degrees.items(), key=lambda x: x[1], reverse=True)
    hub_proteins = [node for node, degree in sorted_degree[:top_n]]
    hub_protein_degrees = {node: degrees[node] for node in hub_proteins}


    # node color map: hub proteins in orange, others in skyblue
    node_colors = ['orange' if node in hub_proteins else 'skyblue' for node in H.nodes()]

    # labes - include degree for hub proteins
    labels = {node: f"{node}\n({degrees[node]})" if node in hub_proteins else node for node in H.nodes()}

    fig, ax = plt.subplots(figsize=(12, 12))
    nx.draw_networkx_edges(H, pos, ax=ax, 
                           edge_color='gray', alpha=0.6)

    nx.draw_networkx_nodes(H, pos, ax=ax, 
                           node_size=node_sizes, node_color=node_colors)

    nx.draw_networkx_labels(H, pos, ax=ax, labels=labels, font_size=12, font_weight='bold')

    ax.set_title(title, fontsize=20, fontweight='bold')
    ax.axis('off')
    plt.tight_layout()

    if save_dir:
        plt.savefig(os.path.join(save_dir, f"{dataset}_{disease}_{direction}_hub_proteins.png"), bbox_inches='tight', dpi=300)



    # print proteins in order of degree
    print(f"Top 20 hub proteins:")
    for node, degree in sorted_degree[:20]:
        print(f"Hub protein: {node}, Degree: {degree}")

    # return proteins from largest connected component in order of degree
    return [protein for protein, degree in sorted_degree if protein in largest_cc]

LIB_DIR = PROJECT_ROOT / 'data' / 'gene_set_libraries'

def get_library_cached(name):
    os.makedirs(LIB_DIR, exist_ok=True)
    path = LIB_DIR / f'{name}.json'
    if not path.exists():                                   # needs internet only on the first call
        lib = gp.get_library(name=name, organism='Human')   # dict: term -> list of genes
        with open(path, 'w') as f:
            json.dump(lib, f)
    with open(path) as f:
        return json.load(f)

def run_ora(significant_proteins: list, label, min_proteins = 2, out_dir=None, background=None):
    """
    Run Over-Representation Analysis (ORA) on the list of significant proteins.
    """

    if len(significant_proteins) < min_proteins:
        print(f"Not enough significant proteins for ORA (found {len(significant_proteins)}, required {min_proteins})")
        return pd.DataFrame(), pd.DataFrame()


    # map significant proteins to HGNC symbols for ORA
    significant_proteins = [IBDOME92_TO_HGNC.get(p, p) for p in significant_proteins]

    if background is not None:
        background = sorted({IBDOME92_TO_HGNC.get(p, p) for p in background})
        bg_set = set(background)
        dropped = [p for p in significant_proteins if p not in bg_set]
        significant_proteins = [p for p in significant_proteins if p in bg_set]
        if dropped:
            print(f'ORA: {len(dropped)} proteins not in background and dropped: {dropped}')
        if len(significant_proteins) < min_proteins:
            print('Not enough proteins left after restricting to the background')
            return pd.DataFrame(), pd.DataFrame()
        print(f'ORA background: {len(background)} measured proteins')

    print(f'ORA: {label} with {len(significant_proteins)} significant proteins')

    # create a list of protein names
    protein_list = significant_proteins 

    # run ORA
    results = {}
    full_results_df = pd.DataFrame()
    sig_results_df = pd.DataFrame()

    for db_key, db_name in DATABASES.items():
        print(f"Running ORA for {db_name}")
        if background is None:
            time.sleep(10)  # to avoid hitting API rate limits

            # new_dir = os.path.join(out_dir, f"{db_name.replace(' ', '_')}")
            # os.makedirs(new_dir, exist_ok=True)

            enr = gp.enrichr(gene_list=protein_list,
                            gene_sets=db_key,
                            organism='human',
                            verbose=False,
                            outdir=None)  # do not save to disk, we will save manually below

        else:
            enr = gp.enrichr(gene_list=protein_list,
                            gene_sets=get_library_cached(db_key),
                            verbose=False,
                            outdir=None,  # do not save to disk, we will save manually below
                            background=background)

        results_df = enr.results.copy()
        results_df["Gene_set"] = db_key

        results_df['Term_clean'] = (
            results_df['Term']
            .str.replace(r'\s+R-HSA-\d+', '', regex=True)  # Remove R-HSA-IDs
            .str.replace(r'\s+\(GO:\d+\)', '', regex=True)
            .str.strip()  # Remove leading/trailing whitespace
        )
        full_results_df = pd.concat([full_results_df, results_df], ignore_index=True)
        sig = results_df[results_df['Adjusted P-value'] < 0.05
                         ].sort_values(by='Adjusted P-value', ascending=True)

        sig_results_df = pd.concat([sig_results_df, sig], ignore_index=True)

        print(f"{db_name}: {len(sig)} significant terms found")
        
        # print(f"Significant terms in {db_name}:")
        # print(sig)

        if len(sig) > 0:
            top = sig.iloc[0]
            print(f"Top term in {db_name}: {top['Term_clean'][:50]} with FDR q-val {top['Adjusted P-value']:.2e}")

        results[db_name] = sig

    full_results_df.to_csv(os.path.join(out_dir, f"ora_results.csv"), index=False)
    sig_results_df.to_csv(os.path.join(out_dir, f"ora_significant_results.csv"), index=False)

    return full_results_df, sig_results_df # empty if no terms / significant terms found


# panel figures
def volcano_panel(dataset_list, disease, seed, log2fc_threshold=0.5, alpha=0.05, comparison='C1_vs_C2', show_replicated=False):
    assert len(dataset_list) == 2, 'replication panel is built for 2 cohorts'
    limma = {}
    for ds in dataset_list:
        path = (PROJECT_ROOT / 'outputs' / 'model_results' / f'seed_{seed}' / ds / f'{ds}_{disease}'
                / 'r_results' / 'full_limma.csv')
        limma[ds] = pd.read_csv(path)

    rep_set, r, limma = replicated_proteins(limma, comparison, log2fc_threshold, alpha)
    print(f'{len(rep_set)} proteins significant in both cohorts with the same direction; '
          f'Spearman r of logFC across shared proteins = {r:.2f}')

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    for i, (ds, ax) in enumerate(zip(dataset_list, axes)):
        volcano_plot(limma[ds], dataset=ds, disease=disease, comparison=comparison,
                     log2fc_threshold=log2fc_threshold, alpha=alpha, 
                     replicated=rep_set if show_replicated else None, 
                     ax=ax)
        ax.set_title(f"{DATASET_MAP[ds]}", fontweight='bold', fontsize=22)
        ax.set_title(f"{chr(97 + i)})", loc='left', fontweight='bold', fontsize=24)
    fig.suptitle(f'Cross-cohort volcano plots (fold-change correlation r = {r:.2f})',
                 fontsize=24, fontweight='bold')
    plt.tight_layout()

    fig_dir = os.path.join(PROJECT_ROOT, 'outputs', 'model_results', f'seed_{seed}')
    os.makedirs(fig_dir, exist_ok=True)
    if show_replicated:
        fig_path = os.path.join(fig_dir, 'cross_cohort_volcano_replicated.png')
    else:
        fig_path = os.path.join(fig_dir, 'cross_cohort_volcano.png')
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()

def gsea_dot_panel(dataset, disease_list, seed, settings, top_n=10):
    """
    Create a panel of GSEA dot plots for the given dataset and list of diseases.
    """

    fig, axes = plt.subplots(len(disease_list), 1, figsize=(16, 8*len(disease_list)))

    for i, disease in enumerate(disease_list):
        values = settings[i]
        gsea_results = run_gsea(dataset=dataset, disease=disease, seed=seed, comparison='C1_vs_C2',
                                min_pathway_size=values['min_pathway_size'],
                                max_pathway_size=values['max_pathway_size'])

        ax = axes[i] if len(disease_list) > 1 else axes


        gsea_dot_plot(gsea_results, comparison='C1_vs_C2', 
                      threshold=values['threshold'], 
                      statistic=values['statistic'], top_n=top_n, 
                      title=f"{DATASET_MAP[dataset]} - {disease}", dataset=dataset, 
                      disease=disease, save_dir=None, ax=ax)
        
        ax.set_title(f"{disease}", fontweight='bold', fontsize=22)
        ax.set_title(f"{chr(97+i)})", loc='left', fontweight='bold', fontsize=24)

    fig.suptitle(f"{DATASET_MAP[dataset]} - GSEA Dot Plots", fontsize=24, fontweight='bold')
    plt.tight_layout()
    
    fig_dir = os.path.join(PROJECT_ROOT, "outputs", "model_results", f"seed_{seed}", f"{dataset}")
    os.makedirs(fig_dir, exist_ok=True)
    fig_path = os.path.join(fig_dir, f"gsea_dot_panel.png")
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')

    plt.close()
    print(f"GSEA dot panel saved to {fig_path}")


# PPI
def get_string_network(proteins, label,
                       score_threshold=400,
                       species=9606,  # human
                       out_dir=None):
    """
    Query STRING API for PPI network
    score_threhsold: 400 = medium confidence, 700 = high confidence
    """
    print(f"\n{label}: {len(proteins)} proteins")

    # Map protein names to STRING IDs
    url_map = ('https://string-db.org/'
                'api/json/get_string_ids')
    params  = {
        'identifiers': '\n'.join(proteins),
        'species'    : species,
        'limit'      : 1,
        'echo_query' : 1,
    }

    try:
        r = requests.post(
            url_map,
            data=params,
            timeout=30)
        r.raise_for_status()
        mapped = r.json()
    except Exception as e:
        print(f'  Mapping failed: {e}')
        return None, None

    string_ids = [
        m['stringId'] for m in mapped
        if 'stringId' in m]
    mapped_prots = [
        m['queryItem'] for m in mapped
        if 'stringId' in m]

    print(f'  Mapped: {len(string_ids)}'
            f'/{len(proteins)} proteins')

    print(f'  Unmapped: {len(proteins) - len(string_ids)} proteins -- {set(proteins) - set(mapped_prots)}')

    if len(string_ids) < 3:
        print('  Too few proteins mapped')
        return None, None

    time.sleep(1)

    # Get interactions
    url_net = ('https://string-db.org/'
                'api/json/network')
    params2 = {
        'identifiers'     : '\n'.join(
            string_ids[:100]),
        'species'         : species,
        'required_score'  : score_threshold,
        'network_type'    : 'functional',
    }

    try:
        r2 = requests.post(
            url_net,
            data=params2,
            timeout=60)
        r2.raise_for_status()
        interactions = r2.json()
    except Exception as e:
        print(f'  Network query failed: {e}')
        return None, None

    if not interactions:
        print('  No interactions found')
        return None, None

    edges = pd.DataFrame(interactions)
    print(f'  Interactions: {len(edges)}')
    print(f'  Unique proteins in network: '
            f'{len(set(edges["preferredName_A"].tolist() + edges["preferredName_B"].tolist()))}')

    if out_dir is not None:
        edges.to_csv(
            f'{out_dir}/'
            f'{label.replace(" ","_")}.csv',
            index=False)

    return edges, mapped_prots

# ── Network metrics ───────────────────────────────
def network_metrics(edges, label):
    if edges is None or len(edges) == 0:
        print(f'{label}: no network')
        return

    G = nx.Graph()
    for _, row in edges.iterrows():
        G.add_edge(
            row['preferredName_A'],
            row['preferredName_B'],
            weight=row['score'])

    print(f'\n{label} network metrics:')
    print(f'  Nodes    : {G.number_of_nodes()}')
    print(f'  Edges    : {G.number_of_edges()}')
    print(f'  Density  : '
          f'{nx.density(G):.4f}')

    if nx.is_connected(G):
        print(f'  Diameter : '
              f'{nx.diameter(G)}')
        print(f'  Avg path : '
              f'{nx.average_shortest_path_length(G):.2f}')

    # Hub proteins (highest degree)
    degree = dict(G.degree())
    hubs   = sorted(degree.items(),
                     key=lambda x: x[1],
                     reverse=True)[:10]
    print(f'\n  Hub proteins (top 10):')
    for prot, deg in hubs:
        print(f'    {prot}: degree={deg}')

    # Betweenness centrality
    bc = nx.betweenness_centrality(G)
    bc_top = sorted(bc.items(),
                     key=lambda x: x[1],
                     reverse=True)[:5]
    print(f'\n  Top betweenness centrality:')
    for prot, score in bc_top:
        print(f'    {prot}: {score:.4f}')

    return G

# ── PPI visualisation ─────────────────────────────
def plot_ppi_network(edges_dict, title, fname):

    fig, axes = plt.subplots(
        1, len(edges_dict),
        figsize=(8*len(edges_dict), 6))
    fig.patch.set_facecolor('white')

    if len(edges_dict) == 1:
        axes = [axes]

    for ax, (label, edges) in zip(
            axes, edges_dict.items()):
        if edges is None or len(edges)==0:
            ax.text(0.5, 0.5,
                        'No network',
                        ha='center',
                        va='center',
                        transform=ax.transAxes)
            continue

        G = nx.Graph()  
        for _, row in edges.iterrows():
            G.add_edge(
                row['preferredName_A'],
                row['preferredName_B'],
                weight=row['score'])

        # Layout
        if len(G) < 30:
            pos = nx.spring_layout(
                G, k=2, seed=42)
        else:
            pos = nx.kamada_kawai_layout(G)

        # Node size by degree
        degrees   = dict(G.degree())
        node_sizes = [
            500 + degrees[n]*100
            for n in G.nodes()]

        sorted_degrees = sorted(
            degrees.items(),
            key=lambda x:x[1],
            reverse=True)
        
        hub_nodes = {
            n:n for n,d in sorted_degrees[:5]}

        node_colors = ['orange' if node in hub_nodes else "skyblue" for node in G.nodes()]

        # Edge width by score
        weights   = [
            G[u][v]['weight']
            for u,v in G.edges()]

        nx.draw_networkx_edges(
            G, pos, ax=ax,
            width=[1 + 4 * w for w in weights],
            alpha=0.4,
            edge_color="#342B2B")

        nx.draw_networkx_nodes(
            G, pos, ax=ax,
            node_size=node_sizes,
            node_color=node_colors,
            alpha=1)

        # name (degree) for hub nodes
        labels = {n: f'{n}\n({degrees[n]})' for n in hub_nodes}
        nx.draw_networkx_labels(
            G, pos, labels, ax=ax,
            font_size=20,
            font_weight='bold',
            font_color='black')

        # non hub nodes - all nodes not in hub_nodes
        non_hub_nodes = {
            n:n for n in G.nodes()
            if n not in hub_nodes
        }

        nx.draw_networkx_labels(
            G, pos, non_hub_nodes, ax=ax,
            font_size=18,
            font_weight='normal',
            font_color='black')

        # ax.set_facecolor('#F8F9FA')
        ax.axis('off')
        ds = label.split('_', 1)[0]
        if ds not in DATASET_MAP.keys():
            label_string = label.split('_', 1)[1].replace('_', ' ')
        else:
            label_string = DATASET_MAP[ds] + ' ' + label.split('_', 1)[1].replace('_', ' ')
        ax.set_title(
            f'{label_string}\n'
            f'{G.number_of_nodes()} nodes | '
            f'{G.number_of_edges()} edges',
            fontsize=20,
            fontweight='700',
            loc='left')
    # increase space between subplot and suptitle
    plt.suptitle(title,
                 fontsize=24,
                 fontweight='900')
    plt.tight_layout()
    plt.savefig(fname, dpi=200,
                    bbox_inches='tight',
                    facecolor='white')
    plt.close()
    print(f'Saved: {os.path.basename(fname)}')


def make_hallmark_plot(dataset, disease, seed, direction='up'):
    ora_dir = PROJECT_ROOT / "outputs" / "model_results" / f"seed_{seed}" / f"{dataset}" \
        / f"{dataset}_{disease}" / "ora_results" / f"C1_{direction}"

    path = os.path.join(ora_dir, "ora_significant_results.csv")

    if not os.path.exists(path):
        print(f"No significant ORA results found for {dataset} {disease}")
        return

    sig_df = pd.read_csv(path)

    fig, ax = plt.subplots(figsize=(12, 9))
    hallmark_df = sig_df[sig_df['Gene_set'] == 'MSigDB_Hallmark_2020'].copy()
    if hallmark_df.empty:
        print(f"No significant ORA (Hallmark) results found for {dataset} {disease}")

    else:
        hallmark_df['log_fdr'] = -np.log10(sig_df['Adjusted P-value'].clip(lower=1e-300))

        hallmark_df = hallmark_df.sort_values(by='log_fdr', ascending=True).tail(10)

        fig.patch.set_facecolor('white')
        ax.set_facecolor('#FAFAFA')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.grid(axis='x', alpha=0.2,
                linestyle='--', color='#ccc',
                zorder=0)
        ax.tick_params(length=0)

        norm   = plt.Normalize(
            hallmark_df['log_fdr'].min(),
            hallmark_df['log_fdr'].max())
        cmap   = mpl.colormaps.get_cmap('YlOrRd')
        colors = [cmap(0.4+0.5*norm(v))
                    for v in hallmark_df['log_fdr']]

        bars = ax.barh(
            range(len(hallmark_df)),
            hallmark_df['log_fdr'],
            color=colors,
            height=0.65,
            edgecolor='white',
            linewidth=0.8,
            zorder=3)

        for bar, (_, row) in zip(
                bars, hallmark_df.iterrows()):
            ax.text(
                bar.get_width()+0.1,
                bar.get_y()+bar.get_height()/2,
                f'{bar.get_width():.1f}',
                ha='left', va='center', fontsize=9.5,
                color='#444', fontweight='600')

        ax.axvline(-np.log10(0.05),
                    color='#E24B4A',
                    linewidth=1.5,
                    linestyle=':', alpha=0.8,
                    label='FDR=0.05')
        ax.set_yticks(range(len(hallmark_df)))
        ax.set_yticklabels(
            [t[:55] for t in
                hallmark_df['Term_clean']], fontsize=10)
        ax.set_xlabel('-log10 (FDR q-value)',
                        fontsize=12)
        ax.legend(fontsize=10)
        ax.set_title(
            f'{disease.upper()} C1 — '
            f'Hallmark pathway enrichment\n'
            f'ORA | {len(hallmark_df)} significant pathways | '
            f'C1 {direction}-regulated proteins',
            fontsize=12, fontweight='700',
            loc='left', pad=10)

        plt.tight_layout()
    figures_dir = PROJECT_ROOT / 'outputs' / 'model_results' / f'seed_{seed}' / f'{dataset}' / f'{dataset}_{disease}' / 'figures'
    fname = (f'{figures_dir}/'
                f'hallmark_{disease}_{direction}.png')
    plt.savefig(fname, dpi=200,
                    bbox_inches='tight',
                    facecolor='white')
    plt.close()
    print(f'Saved: hallmark_{disease}_{direction}.png')

def make_hallmark_panel(dataset, seed):
    fig, axes = plt.subplots(
        1, 2, figsize=(18, 9),
        gridspec_kw={'width_ratios':[1,1]}
    )
    fig.patch.set_facecolor('white')

    for ax, disease in zip(axes, ['CD', 'UC']):
        ora_dir = PROJECT_ROOT / "outputs" / "model_results" / f"seed_{seed}" / f"{dataset}" / f"{dataset}_{disease}" / "ora_results"
        path = os.path.join(ora_dir, "ora_significant_results.csv")

        if not os.path.exists(path):
            print(f"ORA results not found for {dataset} {disease} at {path}")
            continue

        sig_df = pd.read_csv(path)
        hallmark_df = sig_df[sig_df['Gene_set'] == 'MSigDB_Hallmark_2020'].copy()
        if hallmark_df.empty:
            print(f"No significant ORA (Hallmark) results found for {dataset} {disease}")
        else:
            hallmark_df['log_fdr'] = -np.log10(sig_df['Adjusted P-value'].clip(lower=1e-300))
            hallmark_df = hallmark_df.sort_values(by='log_fdr', ascending=True).tail(10)

            ax.set_facecolor('#FAFAFA')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(False)
            ax.grid(axis='x', alpha=0.2,
                    linestyle='--', color='#ccc',
                    zorder=0)
            ax.tick_params(length=0)

            norm   = plt.Normalize(
                hallmark_df['log_fdr'].min(),
                hallmark_df['log_fdr'].max())
            cmap   = mpl.colormaps.get_cmap('YlOrRd')
            colors = [cmap(0.4+0.5*norm(v))
                        for v in hallmark_df['log_fdr']]

            bars = ax.barh(
                range(len(hallmark_df)),
                hallmark_df['log_fdr'],
                color=colors,
                height=0.65,
                edgecolor='white',
                linewidth=0.8,
                zorder=3)

            for bar, (_, row) in zip(
                    bars, hallmark_df.iterrows()):
                ax.text(
                    bar.get_width()+0.1,
                    bar.get_y()+bar.get_height()/2,
                    f'{bar.get_width():.1f}',
                    va='center',
                    ha='left',
                    color='#444', fontweight='600')

            ax.axvline(-np.log10(0.05),
                        color='#E24B4A',
                        linewidth=1.5,
                        linestyle=':', alpha=0.8,
                        label='FDR=0.05')
            ax.set_yticks(range(len(hallmark_df)))
            ax.set_yticklabels(
                [t[:55] for t in
                    hallmark_df['Term']])
            ax.set_xlabel('-log10 (FDR q-value)')
            ax.legend()
            ax.set_title(
                f'{disease.upper()} C1 — '
                f'Hallmark pathway enrichment\n'
                f'ORA | {len(hallmark_df)} significant | '
                f'C1 (up-regulated proteins)', fontweight='700',
                loc='left', pad=10)

    plt.tight_layout()
    figures_dir = PROJECT_ROOT / 'outputs' / 'model_results' / f'seed_{seed}' / f"{dataset}"
    fname = (f'{figures_dir}/'
                f'hallmark_panel.png')
    plt.savefig(fname, dpi=200,
                    bbox_inches='tight',
                    facecolor='white')
    plt.close()
    print(f'Saved: hallmark_panel.png')


def make_hallmark_panel_v2(dataset, seed):
    # hallmark panel v2 same axis for CD and UC - cd bar coloured red, uc bar coloured blue

    fig, ax = plt.subplots(figsize=(12, 10))
    fig.patch.set_facecolor('white')

    dfs = {}
    for direction in ['up', 'down']:
        ora_dir = PROJECT_ROOT / 'outputs' / 'model_results' / f'seed_{seed}' / f'{dataset}' / f'{dataset}_CD' / 'ora_results'
        path = f'{ora_dir}/C1_{direction}/ora_significant_results.csv'

        if not os.path.exists(path):
            print(f"ORA results not found for {dataset} CD {direction} at {path}")
            dfs[direction] = pd.DataFrame(columns=['Term', 'log_fdr'])
            continue

        full_df = pd.read_csv(path)
        hallmark_df = full_df[full_df['Gene_set'] == 'MSigDB_Hallmark_2020'].copy()
        hallmark_df['log_fdr'] = -np.log10(hallmark_df['Adjusted P-value'].clip(lower=1e-300))
        dfs[direction] = hallmark_df[['Term', 'log_fdr']]

    # outer merge -- union of pathways significant in EITHER disease
    merged = pd.merge(
        dfs['up'].rename(columns={'log_fdr': 'up'}),
        dfs['down'].rename(columns={'log_fdr': 'down'}),
        on='Term', how='outer'
    )
    if merged.empty:
        print('No significant pathways in either cohort')
        return

    merged['max_sig'] = merged[['up', 'down']].max(axis=1)
    merged = merged.sort_values('max_sig', ascending=True).reset_index(drop=True)

    ax.set_facecolor('#FAFAFA')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.grid(axis='x', alpha=0.2, linestyle='--', color='#ccc', zorder=0)
    ax.tick_params(length=0, labelsize=14)

    y = np.arange(len(merged))
    bar_h = 0.35
    cd_color, uc_color = '#D62728', '#1F77B4'   # red, blue

    bars_up = ax.barh(y - bar_h/2, merged['up'].fillna(0), height=bar_h,
                      color=cd_color, label='up', edgecolor='white', linewidth=0.8, zorder=3)
    bars_down = ax.barh(y + bar_h/2, merged['down'].fillna(0), height=bar_h,
                      color=uc_color, label='down', edgecolor='white', linewidth=0.8, zorder=3)

    for bar, val in zip(bars_up, merged['up']):
        if pd.notna(val):
            ax.text(bar.get_width()+0.1, bar.get_y()+bar.get_height()/2, f'{val:.1f}',
                    va='center', color='#444', fontweight='600', fontsize=14)
    for bar, val in zip(bars_down, merged['down']):
        if pd.notna(val):
            ax.text(bar.get_width()+0.1, bar.get_y()+bar.get_height()/2, f'{val:.1f}',
                    va='center', color='#444', fontweight='600', fontsize=14)

    ax.axvline(-np.log10(0.05), color='#E24B4A', linewidth=1.5, linestyle=':', alpha=0.8, label='FDR=0.05')
    ax.set_yticks(y)
    ax.set_yticklabels([t[:55] for t in merged['Term']])
    ax.set_xlabel('-log10 (FDR q-value)')
    ax.legend()
    ax.set_title('CD (C1 Up vs Down) — ORA\nHallmark pathway enrichment',
                 fontweight='700', loc='left', pad=10)

    plt.tight_layout()
    figures_dir = PROJECT_ROOT / 'outputs' / 'model_results' / f'seed_{seed}' / f'{dataset}' / f'{dataset}_CD' / 'figures'
    fname = f'{figures_dir}/hallmark_panelv2.png'
    plt.savefig(fname, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'Saved: hallmark_panelv2.png')


def make_heatmap(dataset, disease, seed):
    limma_path = PROJECT_ROOT / "outputs" / "model_results" / f"seed_{seed}" / f"{dataset}"/ f"{dataset}_{disease}" \
        / "r_results" / "full_limma.csv"

    limma_df = pd.read_csv(limma_path)

    data_dir = PROJECT_ROOT / 'data' / f'{dataset}' / 'preprocessed' / f'{disease.lower()}'

    id_col = 'subject_id' if dataset =='ibdome' or dataset == 'joint' else 'id'
    disease_col = 'disease' if dataset =='ibdome' or dataset == 'joint' else 'diagnosis'

    if dataset == 'ibdome' or dataset == 'ukb':
        meta = pd.read_csv(
                f'{data_dir}/metadata.csv')
    elif dataset == 'joint':
        meta_path = PROJECT_ROOT / 'data' / 'ibdome_ukb' / f"{disease}" / 'processed' / 'metadata.csv'
        meta = pd.read_csv(meta_path)

    if dataset == 'ibdome':
        proteomics = pd.read_csv(
            f'{data_dir}/combat_corrected.csv')
    elif dataset == 'ukb':
        proteomics = pd.read_csv(
            f'{data_dir}/pre_combat.csv')
    elif dataset == 'joint':
        proteomics_path = PROJECT_ROOT / 'data' / 'ibdome_ukb' / f"{disease}" / 'processed' / 'proteomics.csv'
        proteomics = pd.read_csv(proteomics_path)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    p = proteomics.merge(
        meta[[id_col, disease_col]], how='inner', on=id_col)

    prots = proteomics.columns[1:].tolist()
    
    features = p[p[disease_col]==disease].drop([id_col, disease_col], axis=1).values

    labels_dir = PROJECT_ROOT / 'outputs' / 'model_results' / f'seed_{seed}' / f'{dataset}' / f'{dataset}_{disease}'
    labels = pd.read_csv(
        f'{labels_dir}/model_labels.csv')
    
    labels = labels['consensus_labels'].values
    N = len(labels)


    # n_prots = min(len(prots), X.shape[1]) 
    # X       = X[:,:n_prots]
    df_idx  = limma_df.set_index('protein')

    logfc_threshold = 0.5
    fdr_threshold   = 0.05

    # Top 25 C1 + top 5 C2 proteins
    top_c1 = limma_df[limma_df['logFC'] > logfc_threshold].nsmallest(
        25,'adj.P.Val')['protein'].tolist()
    top_c2 = limma_df[limma_df['logFC'] < -logfc_threshold].nsmallest(
        5,'adj.P.Val')['protein'].tolist()
    top_all = top_c1 + top_c2
    # top_all = [p for p in top_all
    #             if p in prots[:n_prots]]

    # limma protein names . for - 
    top_all = [p.replace('.', '-') for p in top_all]

    prot_idx = [prots.index(p)
                    for p in top_all]
    X_sub    = features[:,prot_idx]
    # # Z-score
    # X_z = (X_sub - X_sub.mean(axis=0)) / \
    #       (X_sub.std(axis=0) + 1e-8)

    # Sort by cluster
    sort_idx = np.argsort(labels)
    X_sorted = X_sub[sort_idx].T
    l_sorted = labels[sort_idx]

    # fig, axes = plt.subplots(
    #     1, 2, figsize=(18,12),
    #     gridspec_kw={'width_ratios':[0.04,1]})
    # fig.patch.set_facecolor('white')
    fig, ax = plt.subplots(
        1, 1, figsize=(18,12))
    fig.patch.set_facecolor('white')


    # Colour bar
    # ax_bar = axes[0]
    # ax_bar.set_facecolor('white')
    # for s in ax_bar.spines.values():
    #     s.set_visible(False)
    # for yi, c in enumerate(l_sorted):
    #     ax_bar.barh(yi, 1,
    #                  color=PALETTE[c],
    #                  linewidth=0)
    # ax_bar.set_xlim(0,1)
    # ax_bar.set_ylim(-0.5, N-0.5)
    # ax_bar.set_xticks([])
    # ax_bar.set_yticks([])
    # boundary = (l_sorted==0).sum() - 0.5
    # ax_bar.axhline(boundary,
    #                 color='white',
    #                 linewidth=2)
    boundary = (l_sorted==0).sum() - 0.5
    # Heatmap
    # ax = ax[0]

    im = ax.imshow(
        X_sorted, cmap='RdBu_r',
        vmin=-3, vmax=3,
        aspect='auto')
    ax.axvline(boundary,
                color='white', linewidth=2.5)
    ax.set_yticks(range(len(top_all)))
    ax.set_yticklabels(top_all, fontsize=9,
                        style='italic')
    ax.set_xticks([])
    ax.set_xlabel(
        f'Patients (n={N}) sorted by cluster',
        fontsize=12)
    plt.colorbar(im, ax=ax,
                    label='Protein abundance',
                    shrink=0.5)

    # Cluster labels
    for c in range(2):
        mask = l_sorted==c
        mid  = np.where(mask)[0].mean()
        ax.text(mid, -1.5,
                    f'C{c+1}\n'
                    f'(n={mask.sum()})',
                    ha='center', va='bottom',
                    fontsize=11,
                    fontweight='700',
                    color=PALETTE[c])

    # vertical line at cluster boundary
    ax.axvline((l_sorted==0).sum()-0.5,
                color='black',
                linewidth=1.5,
                linestyle='--', alpha=0.5)

    # # Separator
    # ax.axhline(len(top_c1)-0.5,
    #             color='black',
    #             linewidth=1.5,
    #             linestyle='--', alpha=0.5)
    # ax.text(N+2, len(top_c1)-3,
    #          'C1\nmarkers', fontsize=9,
    #          color=PALETTE[0],
    #          fontweight='700')
    # ax.text(N+2, len(top_c1)+1,
    #          'C2\nmarkers', fontsize=9,
    #          color=PALETTE[1],
    #          fontweight='700')

    ax.set_title(
        f'{disease.upper()} — '
        'Top DE proteins\n'
        f'Top 25 C1 + Top {len(top_c2)} C2 '
        f'| limma (unadjusted) | FDR<0.05',
        fontsize=12, fontweight='700',
        loc='left', pad=10)

    plt.suptitle(
        f'{disease.upper()} proteomic subtypes '
        '— differential abundance heatmap',
        fontsize=13, fontweight='900',
        y=1.01)
    plt.tight_layout()
    dir = PROJECT_ROOT / 'outputs' / 'model_results' / f'seed_{seed}' / f'{dataset}' / f'{dataset}_{disease}' / 'figures'
    fname = f'{dir}/heatmap_{disease}.png'
    plt.savefig(fname, dpi=200,
                    bbox_inches='tight',
                    facecolor='white')
    plt.close()
    print(f'Saved: heatmap_{disease}.png')






def load_hallmark(dataset, seed, direction, disease='CD', cluster='C1', background: bool = False):
    """-log10(FDR) for MSigDB Hallmark terms for one dataset/direction. Empty df if file is missing."""
    ora_results_dir = PROJECT_ROOT / 'outputs' / 'model_results' / f'seed_{seed}' / dataset / f'{dataset}_{disease}' / 'ora_results'
    if background:
        path = ora_results_dir / f'{cluster}_{direction}_background' / 'ora_significant_results.csv'
    else:
        path = ora_results_dir / f'{cluster}_{direction}' / 'ora_significant_results.csv'
    if not os.path.exists(path):
        print(f'ORA results not found for {dataset} {disease} {direction} at {path}')
        return pd.DataFrame(columns=['Term', 'log_fdr'])
    print(f'Loading ORA results for {dataset} {disease} {direction} from {path}')
    df = pd.read_csv(path)
    df = df[df['Gene_set'] == 'MSigDB_Hallmark_2020'].copy()
    df['log_fdr'] = -np.log10(df['Adjusted P-value'].clip(lower=1e-300))
    return df[['Term', 'log_fdr']]


# (up, down) colour per dataset: same hue = same direction, shade = cohort
COHORT_COLORS = {
    0: ('#B71C1C', '#0D47A1'),   # first dataset: dark red / dark blue
    1: ('#EF9A9A', '#90CAF9'),   # second dataset: light red / light blue
}


def cross_cohort_hallmark(datasets, seeds, disease='CD', out_dir=None, background: bool = False):
    """
    One axis, 4 bars per pathway: [ds0 up, ds0 down, ds1 up, ds1 down].
    datasets : list of exactly 2 dataset names
    seeds    : int or dict {dataset: seed}
    """
    assert len(datasets) == 2, 'this layout is built for 2 cohorts'
    if isinstance(seeds, int):
        seeds = {d: seeds for d in datasets}

    # ---- Term, up, down for each dataset ----
    per_ds = {}
    for ds in datasets:
        up = load_hallmark(ds, seeds[ds], 'up', disease, background=background).rename(columns={'log_fdr': 'up'})
        down = load_hallmark(ds, seeds[ds], 'down', disease, background=background).rename(columns={'log_fdr': 'down'})
        per_ds[ds] = pd.merge(up, down, on='Term', how='outer').set_index('Term')

    # ---- rows: union of pathways, strongest result in ANY dataset/direction at the top ----
    stacked = pd.concat([d[['up', 'down']] for d in per_ds.values()])
    if stacked.empty:
        print('No significant pathways in any dataset')
        # empty plot
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.text(0.5, 0.5, 'No significant pathways in any dataset', ha='center', va='center', fontsize=14)
        ax.axis('off')
        os.makedirs(out_dir, exist_ok=True)
        if background:
            fname = f'{out_dir}/hallmark_{"_".join(datasets)}_{disease}_background.png'
        else:
            fname = f'{out_dir}/hallmark_{"_".join(datasets)}_{disease}.png'
        plt.savefig(fname, dpi=200, bbox_inches='tight', facecolor='white')
        plt.close(fig)
        print(f'Saved: {fname}')

        return
    order = (stacked.max(axis=1).groupby(level=0).max().sort_values(ascending=True).index.tolist())
    y = np.arange(len(order))

    fig, ax = plt.subplots(figsize=(13, max(8, 0.9 * len(order) + 2)))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('#FAFAFA')
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.grid(axis='x', alpha=0.2, linestyle='--', color='#ccc', zorder=0)
    ax.tick_params(length=0, labelsize=14)

    bar_h = 0.2
    offsets = [-0.3, -0.1, 0.1, 0.3]       # 4 bars centred on each row (group height 1.0)
    legend_handles, k = [], 0
    for i, ds in enumerate(datasets):
        d = per_ds[ds].reindex(order)
        for direction in ('up', 'down'):
            colour = COHORT_COLORS[i][0 if direction == 'up' else 1]
            bars = ax.barh(y + offsets[k], d[direction].fillna(0), height=bar_h, color=colour,
                           edgecolor='white', linewidth=0.6, zorder=3)
            for bar, val in zip(bars, d[direction]):
                if pd.notna(val):
                    ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2, f'{val:.1f}',
                            va='center', color='#444', fontweight='600', fontsize=9)
            legend_handles.append(mpatches.Patch(color=colour, label=f'{DATASET_MAP.get(ds, ds)} {direction}'))
            k += 1

    ax.axvline(-np.log10(0.05), color='#E24B4A', linewidth=1.5, linestyle=':', alpha=0.8)
    legend_handles.append(Line2D([0], [0], color='#E24B4A', linestyle=':', label='FDR = 0.05'))
    ax.set_yticks(y)
    ax.set_yticklabels([t[:55] for t in order], fontsize=14)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel('-log10 (FDR q-value)', fontsize=18)
    ax.set_ylabel('Pathway', fontsize=18)
    ax.legend(handles=legend_handles, loc='lower right', frameon=False, fontsize=18)
    ax.set_title(f'{disease} (C1 Up vs Down): ORA Hallmark pathway enrichment',
                 fontweight='700', loc='left', pad=10, fontsize=20)

    plt.tight_layout()

    os.makedirs(out_dir, exist_ok=True)
    if background:
        fname = f'{out_dir}/hallmark_{"_".join(datasets)}_{disease}_background.png'
    else:
        fname = f'{out_dir}/hallmark_{"_".join(datasets)}_{disease}.png'
    plt.savefig(fname, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved: {fname}')


def add_cluster_ellipses(ax, xy, labels, colours, conf=0.95, fill_alpha=0.12, lw=2):
    """Draw a `conf` normal-theory ellipse around each cluster. colours: {label: colour}."""
    scale = np.sqrt(chi2.ppf(conf, df=2))            # 95% -> ~2.45 SD along each axis
    for lab in np.unique(labels):
        pts = xy[labels == lab]
        if len(pts) < 3:
            continue
        mean = pts.mean(axis=0)
        vals, vecs = np.linalg.eigh(np.cov(pts.T))
        order = vals.argsort()[::-1]                 # major axis first
        vals, vecs = vals[order], vecs[:, order]
        angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
        width, height = 2 * scale * np.sqrt(vals)
        ax.add_patch(Ellipse(mean, width, height, angle=angle,
                             facecolor=colours[lab], edgecolor=colours[lab],
                             alpha=fill_alpha, zorder=1))
        ax.add_patch(Ellipse(mean, width, height, angle=angle,
                             facecolor='none', edgecolor=colours[lab], lw=lw, zorder=4))

def consensus_panel(datasets, seed, disease='CD', reducer='UMAP', out_dir=None, ellipse_conf=0.95):
    """
    Panel of consensus plots: for each dataset, take the model with the highest ARI to the consensus
    and plot the consensus labels on its 2D projection, with a confidence ellipse per cluster.
    """
    if len(datasets) != 2:
        raise NotImplementedError("Function only works for 2 datasets")
    if reducer not in ('UMAP', 'PCA'):
        raise ValueError(f"Unknown reducer: {reducer}")

    loaded = []                                           # list of (dataset, model_name, z, labels)
    for ds in datasets:
        result_dir = PROJECT_ROOT / 'outputs' / 'model_results' / f'seed_{seed}' / ds / f'{ds}_{disease}'
        info_path = result_dir / 'consensus_info.csv'
        labels_path = result_dir / 'model_labels.csv'
        if not info_path.exists() or not labels_path.exists():
            raise FileNotFoundError(f'Missing consensus_info.csv or model_labels.csv for {ds} {disease} in {result_dir}')

        info = pd.read_csv(info_path)
        best = info.loc[info['ari_to_consensus'].idxmax()]
        model_name = best['model_name'].split('_')[0]
        latent_path = result_dir / 'latent_spaces' / f'{model_name}_z.npy'
        if not latent_path.exists():
            raise FileNotFoundError(f'Latent space not found: {latent_path}')

        z = np.load(latent_path)
        lab = pd.read_csv(labels_path)['consensus_labels'].to_numpy() + 1     # 1-based for plotting
        loaded.append((ds, model_name, z, lab))

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, (ds, model_name, z, lab) in zip(axes, loaded):
        if reducer == 'UMAP':
            red = UMAP(n_components=2, random_state=seed, n_jobs=1)
            xy = red.fit_transform(z)
            xlabel, ylabel = 'UMAP 1', 'UMAP 2'
        else:
            red = PCA(n_components=2, random_state=seed)
            xy = red.fit_transform(z)
            evr = red.explained_variance_ratio_
            xlabel, ylabel = f'PC1 ({evr[0]:.1%})', f'PC2 ({evr[1]:.1%})'

        uniq, counts = np.unique(lab[lab >= 1], return_counts=True)
        colours = dict(zip(uniq, sns.color_palette('Set2', len(uniq))))

        sns.scatterplot(x=xy[:, 0], y=xy[:, 1], hue=lab, palette=colours, ax=ax, legend=False)
        add_cluster_ellipses(ax, xy, lab, colours, conf=ellipse_conf) 
        ax.set_aspect('equal', adjustable='datalim')

        ax.set_title(f'{DATASET_MAP.get(ds, ds)} (n = {len(z)})', fontsize=18)
        ax.set_xlabel(xlabel, fontsize=14)
        ax.set_ylabel(ylabel, fontsize=14)

        handles = [Line2D([0], [0], marker='o', linestyle='', markersize=9,
                    markerfacecolor=colours[u], markeredgecolor=colours[u],
                    label=f'Cluster {u} (n = {c})')
                   for u, c in zip(uniq, counts)]
        
        ax.legend(handles=handles, loc='best', fontsize=14, title_fontsize=16)

    fig.suptitle(f'{reducer} Plots of {disease} Consensus', fontsize=20, fontweight='bold')
    plt.tight_layout()

    out_dir = out_dir or (PROJECT_ROOT / 'outputs' / 'cross_cohort_figures')
    os.makedirs(out_dir, exist_ok=True)
    fname = f'{out_dir}/consensus_panel_{"_".join(datasets)}_{disease}_{reducer}.png'
    plt.savefig(fname, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'Saved: {fname}')


SCATTER_COLOURS = {
    'both_same': '#2CA02C',   # significant in both, same direction
    'both_opp':  '#FF7F0E',   # significant in both, opposite direction
    'only_1':    '#9467BD',   # significant in first cohort only
    'only_2':    '#17BECF',   # significant in second cohort only
    'neither':   '#BBBBBB',
}

def concordance_scatter(limma_by_ds, ds1, ds2, comparison='C1_vs_C2',
                        log2fc_threshold=0.5, alpha=0.05, ax=None):
    a_df = limma_by_ds[ds1]
    b_df = limma_by_ds[ds2]
    a = a_df[a_df['comparison'] == comparison].copy()
    b = b_df[b_df['comparison'] == comparison].copy()

    for d in (a, b):
        d['sig'] = d.apply(lambda r: assign_regulation_colour(r, log2fc_threshold, alpha), axis=1) != 'ns'
    m = a[['protein', 'logFC', 'sig']].merge(b[['protein', 'logFC', 'sig']],
                                              on='protein', suffixes=('_1', '_2'))

    same_sign = np.sign(m['logFC_1']) == np.sign(m['logFC_2'])
    m['cat'] = 'neither'
    m.loc[m['sig_1'] & ~m['sig_2'], 'cat'] = 'only_1'
    m.loc[~m['sig_1'] & m['sig_2'], 'cat'] = 'only_2'
    m.loc[m['sig_1'] & m['sig_2'] & same_sign, 'cat'] = 'both_same'
    m.loc[m['sig_1'] & m['sig_2'] & ~same_sign, 'cat'] = 'both_opp'

    r, p_val = spearmanr(m['logFC_1'], m['logFC_2'])

    print(f"Spearman correlation between {ds1} and {ds2} logFC: r = {r:.3f}, p = {p_val:.3f}")

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 8))
    for cat, colour in SCATTER_COLOURS.items():
        s = m[m['cat'] == cat]
        big = cat in ('both_same', 'both_opp')
        ax.scatter(s['logFC_1'], s['logFC_2'], color=colour, s=60 if big else 25,
                   edgecolor='black' if big else 'none', linewidth=0.8, zorder=3 if big else 2)

    ax.axhline(0, color='black', lw=1); ax.axvline(0, color='black', lw=1)
    lim = [min(m['logFC_1'].min(), m['logFC_2'].min()), max(m['logFC_1'].max(), m['logFC_2'].max())]
    ax.plot(lim, lim, color='black', lw=1, linestyle='--', zorder=1)       # y = x

    # label proteins significant in both cohorts
    both = m[m['cat'].isin(['both_same', 'both_opp'])]
    texts = [ax.text(row['logFC_1'], row['logFC_2'], row['protein'], fontsize=14, fontweight='bold')
             for _, row in both.iterrows()]
    adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle='-', color='black', lw=0.8))

    n_same, n_opp = (m['cat'] == 'both_same').sum(), (m['cat'] == 'both_opp').sum()
    ax.text(0.03, 0.97, f'Spearman r = {r:.2f}  (n = {len(m)} proteins)\n'
                        f'Significant in both: {n_same} concordant, {n_opp} discordant\n'
                        f'log FC threshold = {log2fc_threshold} and Adjusted alpha < {alpha}',
            transform=ax.transAxes, va='top', fontsize=14,
            bbox=dict(boxstyle='round', facecolor='white', edgecolor='#999', alpha=0.9))

    ax.set_xlabel(f'{DATASET_MAP[ds1]} log2 fold change (C1 vs C2)', fontsize=18)
    ax.set_ylabel(f'{DATASET_MAP[ds2]} log2 fold change (C1 vs C2)', fontsize=18)
    ax.tick_params(labelsize=14)
    ax.legend(handles=[
        mpatches.Patch(color=SCATTER_COLOURS['both_same'], label='Both, same direction'),
        mpatches.Patch(color=SCATTER_COLOURS['both_opp'],  label='Both, opposite direction'),
        mpatches.Patch(color=SCATTER_COLOURS['only_1'],    label=f'{DATASET_MAP[ds1]} only'),
        mpatches.Patch(color=SCATTER_COLOURS['only_2'],    label=f'{DATASET_MAP[ds2]} only'),
        mpatches.Patch(color=SCATTER_COLOURS['neither'],   label='Neither'),
    ], loc='lower right', fontsize=12, frameon=True)
    return r
