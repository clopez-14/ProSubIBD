"""
Preprocessing data for UK Biobank and IBDome
"""

from ibd.data import load_raw_metadata, load_raw_proteomics
from ibd.preprocessing import (impute_process,
                               variance_filtering)
from ibd.config import PROJECT_ROOT, IBDOME92_TO_HGNC
from ibd.plotting import set_style, COLOR_MAIN, COLOR_THRESHOLD

from inmoose.pycombat import pycombat_norm

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import seaborn as sns
import os
import re

set_style()

DISEASE = 'CD'

def sort_key(name):
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', name)]


def combat_correction(df, features, batch_labels):
    """
    Apply ComBat batch correction to the data
    """

    # Prepare data for ComBat
    data = df[features].T  # transpose to have features as rows

    corrected_data = pycombat_norm(data, batch=batch_labels)
    return corrected_data.T # transpose back to original shape (samples x features)

def panel_hist(ax, data, threshold, xlabel, title,
                threshold_label, direction='above', unit='%'):
    sns.histplot(data, bins=50, kde=True, color=COLOR_MAIN, edgecolor='white',
                linewidth=0.5, alpha=0.85, ax=ax)
    ax.axvline(threshold, color=COLOR_THRESHOLD, linestyle='--', linewidth=1.5,
            label=f'{threshold_label} = {threshold:.2f}{unit}')

    n_total = len(data)
    n_excluded = int((data > threshold).sum()) if direction == 'above' else int((data < threshold).sum())

    ax.set_xlabel(xlabel)
    ax.set_ylabel('Count')   
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', frameon=False)
    ax.text(0.97, 0.80, f'({n_excluded}/{n_total} excluded)', transform=ax.transAxes,
            ha='right', va='top', fontsize=14, color=COLOR_THRESHOLD, style='italic')

def main():
    datasets = ['ibdome', 'ukb']

    panel_vals = {
        # ibdome
        'a': {'values': None, 'threshold': None,
              'xlabel': 'Missingness (%)', 'title': 'IBDome Sample Missingness', 
              'threshold_label': 'QC Threshold\n', 'direction': 'above'},

        'b': {'values': None, 'threshold': None,
              'xlabel': 'Missingness (%)', 'title': 'IBDome Protein Missingness', 
              'threshold_label': 'QC Threshold\n', 'direction': 'above'},

        'c': {'values': None, 'threshold': None,
              'xlabel': 'Variance (after imputation)', 'title': 'IBDome Protein Variance',
              'threshold_label': '25th percentile\n', 'direction': 'below', 'unit': ''},
        # ukb
        'd': {'values': None, 'threshold': None,
              'xlabel': 'Missingness (%)', 'title': 'UK Biobank Sample Missingness', 
              'threshold_label': 'QC Threshold\n', 'direction': 'above'},

        'e': {'values': None, 'threshold': None,
              'xlabel': 'Missingness (%)', 'title': 'UK Biobank Protein Missingness', 
              'threshold_label': 'QC Threshold\n', 'direction': 'above'},
    }

    for dataset in datasets:
        print(f"Preprocessing: {dataset}")
        print(f"Project root: {PROJECT_ROOT}")
        all_raw_proteomics = load_raw_proteomics(dataset=dataset) # contains both cd and uc

        id_col = 'subject_id' if dataset == 'ibdome' else 'id'
        disease_col = 'disease' if dataset == 'ibdome' else 'diagnosis'
        print(f"ID column: {id_col}")

        print(f"Disease column: {disease_col}")

        print(f"Project root: {PROJECT_ROOT}")


        metadata = load_raw_metadata(dataset)
        idx = metadata[metadata[disease_col] == DISEASE][id_col].values

        print(f"Number of CD samples: {len(idx)}")


        # final step will take the intersection of the features
        cd_features = None

        save_dir = PROJECT_ROOT / "data" / dataset / "preprocessed" / DISEASE.lower()
        os.makedirs(save_dir, exist_ok=True)

        raw_proteomics = all_raw_proteomics[all_raw_proteomics[id_col].isin(idx)].copy()

        print(f"Original data shape: {raw_proteomics.shape}")

        if dataset == 'ukb':
            print(f"Filtering UKB proteomics data to only include features that are in the processed IBDome Panel")

            panel_path = PROJECT_ROOT / "data" / "ibdome" / "preprocessed" / DISEASE.lower() / f"final_{DISEASE.lower()}_features.txt"

            with open(panel_path, 'r') as f:
                panel_features = [line.strip() for line in f] # protein names should be in HGNC gene symbols
            
            print(f"Number of features in IBDome panel: {len(panel_features)}")

            raw_proteomics = raw_proteomics[raw_proteomics.columns.intersection(panel_features + [id_col])].copy()

            print(f"Data shape after filtering to IBDome panel: {raw_proteomics.shape}")


        """
        1. QC Filtering: remove samples, then features with 30% threshold
        """    
        qc_threshold = 0.3

        sample_missingness = raw_proteomics.isnull().mean(axis=1)
        raw_proteomics = raw_proteomics[sample_missingness <= qc_threshold].copy()

        # exclude features with more than 30% missing values
        ids = raw_proteomics[id_col]
        raw_proteomics = raw_proteomics.drop(columns=[id_col])
        feature_missingness = raw_proteomics.isnull().mean(axis=0)
        keep_idx = feature_missingness <= qc_threshold
        raw_proteomics = raw_proteomics.loc[:, keep_idx].copy()
        raw_proteomics.insert(0, id_col, ids)  # add id column

        print(f"Data shape after QC filtering (including id): {raw_proteomics.shape}")


        """
        2. Impute
        """
        impute_methods = ['mice', 'knn', 'median']
        imputed_features, significantly_changed = impute_process(impute_methods,
        data=raw_proteomics, id=id_col, feature_list=raw_proteomics.columns.tolist()[1:], 
        fdr_method='bonferroni', alpha=0.01)

        print(f"Imputation completed. {len(imputed_features)} features imputed. {len(significantly_changed)} features significantly changed after imputation.")

        imputed_df = raw_proteomics[[id_col] + list(imputed_features.keys())].copy()

        for f in imputed_features.keys():
            imputed_df[f] = imputed_features[f]

        features_after_impute = list(imputed_features.keys())
        print(f"Keeping {len(features_after_impute)} features after imputation.")
        print(f"Data shape after imputation (including id): {imputed_df.shape}")

        if dataset == 'ibdome':
            """
            3. Variance filtering: remove features with variance below the 25th percentile
            """
            final_features, variances, variance_threshold = variance_filtering(imputed_df, feature_list=features_after_impute, percentile=25)
            vf_df = imputed_df[[id_col] + final_features].copy()
            print(f"Data shape after variance filtering (including id): {vf_df.shape}")
            print(f"Number of features after variance filtering: {len(final_features)}")
            print(f"Variance threshold (25th percentile): {variance_threshold:.4f}")

        else:
            print(f"Skipping variance filtering for {dataset}. Using features after imputation.")
            vf_df = imputed_df.copy()
            final_features = features_after_impute
            variances = {f: vf_df[f].var() for f in final_features}
            variance_threshold = np.percentile(list(variances.values()), 25)

        # map IBDome protein panel features to HGNC gene symbols for UKB proteomics data
        final_features = [IBDOME92_TO_HGNC.get(f, f) for f in final_features]

        # rename the columns in vf_df to match the final_features
        vf_df.rename(columns={f: IBDOME92_TO_HGNC.get(f, f) for f in vf_df.columns if f != id_col}, inplace=True)
        vf_df.to_csv(save_dir / 'pre_combat.csv', index=False)

        with open(save_dir / 'final_cd_features.txt', 'w') as f:
            for feature in sorted(final_features, key=sort_key):
                f.write(f"{feature}\n")

        # figure values
        if dataset == 'ibdome':
            panel_vals['a']['values'] = sample_missingness.values * 100
            panel_vals['a']['threshold'] = qc_threshold * 100

            panel_vals['b']['values'] = feature_missingness.values * 100
            panel_vals['b']['threshold'] = qc_threshold * 100

            panel_vals['c']['values'] = [variances[f] for f in features_after_impute]
            panel_vals['c']['threshold'] = variance_threshold
        else:
            panel_vals['d']['values'] = sample_missingness.values * 100
            panel_vals['d']['threshold'] = qc_threshold * 100

            panel_vals['e']['values'] = feature_missingness.values * 100
            panel_vals['e']['threshold'] = qc_threshold * 100
        
        # figure
        # figure_dir = PROJECT_ROOT / "outputs" / "figures" / dataset / DISEASE.lower()
        # os.makedirs(figure_dir, exist_ok=True)

        # fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
        
        # panel_hist(axes[0], sample_missingness.values * 100, qc_threshold * 100,
        #         xlabel='Missingness (%)', title='Sample missingness',
        #         panel_label='(a)', threshold_label='QC Threshold\n', direction='above')

        # panel_hist(axes[1], feature_missingness.values * 100, qc_threshold * 100,
        #         xlabel='Missingness (%)', title='Protein missingness',
        #         panel_label='(b)', threshold_label='QC Threshold\n', direction='above')

        # variances = [variances[f] for f in features_after_impute]

        # panel_hist(axes[2], variances, variance_threshold,
        #         xlabel='Variance (after imputation)', title='Protein variance',
        #         panel_label='(c)', threshold_label='25th percentile\n', direction='below', unit='')

        # fig.suptitle("Preprocessing Summary (QC, Imputation, Variance Filtering, Standardisation)", fontsize=16, fontweight='bold')
        # fig.tight_layout()

        # # fig.savefig(figure_dir / 'qc_summary_panel.pdf')   # vector, for the manuscript/submission
        # fig.savefig(figure_dir / 'qc_summary_panel.png')   # 300dpi raster, for quick previews/slides
        # plt.close(fig)


        if dataset == 'ibdome':
            metadata = load_raw_metadata(dataset)
            merged_df = vf_df.merge(metadata[[id_col, 'dataset']], on=id_col, how='inner')

            ibdome_batch_mapping = {
                'ibdome_berlin': 0,
                'ibdome_erlangen': 1
            }

            batch_labels = merged_df['dataset'].map(ibdome_batch_mapping).values

            combat_corrected_df = combat_correction(vf_df, final_features, batch_labels)
            combat_corrected_df.insert(0, id_col, vf_df[id_col])  # add id column back to the corrected dataframe
            combat_corrected_df.to_csv(save_dir / 'combat_corrected.csv', index=False)
            print(f"Data shape after ComBat batch correction (including id): {combat_corrected_df.shape}")

        # metadata
        metadata = load_raw_metadata(dataset) # raw

        idx = combat_corrected_df[id_col].values if dataset == 'ibdome' else vf_df[id_col].values
        disease_metadata = metadata[metadata[id_col].isin(idx)].copy()

        disease_metadata.to_csv(save_dir / 'metadata.csv', index=False)

    # create a combined figure for both datasets
    fig = plt.figure(figsize=(16, 8))
    gs = GridSpec(2, 6, figure=fig)
    slots = [gs[0, 0:2], gs[0, 2:4], gs[0, 4:6], gs[1, 1:3], gs[1, 3:5]]

    for slot, panel in zip(slots, ['a', 'b', 'c', 'd', 'e']):
        ax = fig.add_subplot(slot)
        panel_hist(ax, panel_vals[panel]['values'], panel_vals[panel]['threshold'],
                xlabel=panel_vals[panel]['xlabel'], title=panel_vals[panel]['title'],
                threshold_label=panel_vals[panel]['threshold_label'],
                direction=panel_vals[panel]['direction'], unit=panel_vals[panel].get('unit', '%'))

    fig.suptitle("Preprocessing Summary", fontsize=20, fontweight='bold')
    fig.tight_layout()
    combined_figure_dir = PROJECT_ROOT / "outputs" / "figures" / "combined"
    os.makedirs(combined_figure_dir, exist_ok=True)
    fig.savefig(combined_figure_dir / 'cd_qc_summary_panel_combined.png')   # 300dpi raster, for quick previews/slides
    plt.close(fig)

if __name__ == "__main__":
    main()
    print(f"Preprocessing for {DISEASE} complete for IBDome and UKB")