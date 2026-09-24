"""
Preprocessing data for UK Biobank and IBDome
"""

from ibd.data import load_metadata, load_data
from ibd.preprocessing import (impute_process,
                               variance_filtering,
                               z_score_normalization,
                               int_normalization)
from ibd.config import PROJECT_ROOT
from ibd.plotting import set_style, COLOR_MAIN, COLOR_THRESHOLD

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns
import os

set_style()

# load dataset
dataset = 'ukb'


print(f"Preprocessing: {dataset}")
print(f"Project root: {PROJECT_ROOT}")
all_raw_proteomics = load_data(source=dataset, dataset='proteomics', raw=True)

id_col = 'subject_id' if dataset == 'ibdome' else 'id'
print(f"ID column: {id_col}")


print(f"Project root: {PROJECT_ROOT}")


metadata = load_metadata(dataset)
cd_idx = metadata[metadata['disease'] == 'CD'][id_col].values
uc_idx = metadata[metadata['disease'] == 'UC'][id_col].values

print(f"Number of CD samples: {len(cd_idx)}")
print(f"Number of UC samples: {len(uc_idx)}")
print(f"Total number of samples: {len(cd_idx) + len(uc_idx)}")

# final step will take the intersection of the features
cd_features = None
uc_features = None

after_impute = {}
vs = {} # variances
v_thresholds = {} # variance thresholds
s_missingness = {} # sample missingness
p_missingness = {} # protein missingness

if dataset == 'ukb':
    # for UKB, we use the same features used for IBDome

    ibdome_final_features_file = PROJECT_ROOT / "data" / "ibdome" / "preprocessed_v2" / "final_features.txt"
    with open(ibdome_final_features_file, 'r') as f:
        final_features = [line.strip() for line in f.readlines()]
    print(f"Number of final features from IBDome: {len(final_features)}")

    ibdome_to_HGNC = {
        'IL8': 'CXCL8', 'MCP-1': 'CCL2', 'MCP-2': 'CCL8', 'MCP-3': 'CCL7', 'MCP-4': 'CCL13',
        '4E-BP1': 'EIF4EBP1', 'ST1A1': 'SULT1A1', 'TRANCE': 'TNFSF11', 'EN-RAGE': 'S100A12',
        'SCF': 'KITLG', 'TGF-alpha': 'TGFA', 'Flt3L': 'FLT3LG', 'OPG': 'TNFRSF11B', 'IFN-gamma': 'IFNG',
        'IL-17A': 'IL17A', 'IL-17C': 'IL17C', 'IL-12B': 'IL12B', 'IL-18R1': 'IL18R1',
        'IL-10RA': 'IL10RA', 'CASP-8': 'CASP8',
        'MMP-1': 'MMP1', 'MMP-10': 'MMP10', 'FGF-19': 'FGF19', 'FGF-21': 'FGF21', 'FGF-23': 'FGF23',
    }
    print(len(ibdome_to_HGNC))

    # Map IBDome features to HGNC symbols
    final_features = [ibdome_to_HGNC.get(f, f) for f in final_features]

    # For UKB, we will only keep the features that are present in the raw proteomics data
    all_raw_proteomics = all_raw_proteomics[[id_col] + final_features].copy()
    missing_features = set(final_features) - set(all_raw_proteomics.columns.tolist())
    print(f"Missing features in raw ukb: {missing_features}")

    print(f"Shape of raw ukb: {all_raw_proteomics.shape}")

for disease, idx in zip(['CD', 'UC'], [cd_idx, uc_idx]):
    save_dir = PROJECT_ROOT / "data" / dataset / "preprocessed_v2" / disease
    os.makedirs(save_dir, exist_ok=True)
    figure_dir = PROJECT_ROOT /"figures"/ dataset / "preprocessing_v2" / disease
    os.makedirs(figure_dir, exist_ok=True)

    raw_proteomics = all_raw_proteomics[all_raw_proteomics[id_col].isin(idx)].copy()
    # run preprocessing
    print(f"Original data shape: {raw_proteomics.shape}")

    """
    1. QC filtering: remove samples then features with >30% missing values
    """
    qc_threshold = 0.3
    sample_missingness = raw_proteomics.isnull().mean(axis=1)
    raw_proteomics = raw_proteomics[sample_missingness <= qc_threshold]  # remove samples with >30% missing values
    print(f"Shape after sample QC filtering: {raw_proteomics.shape}")

    # exclude features with >30% missing values
    # remove id column from missingness calculation
    ids = raw_proteomics[id_col]
    raw_proteomics = raw_proteomics.drop(columns=[id_col])
    feature_missingness = raw_proteomics.isnull().mean(axis=0)
    keep_idx = feature_missingness <= qc_threshold
    raw_proteomics = raw_proteomics.loc[:, keep_idx]
    # add id column back to the dataframe
    raw_proteomics.insert(0, id_col, ids)


    print(f"Shape after feature QC filtering (including id): {raw_proteomics.shape}")

    """
    2. Imputation: MICE, KNN, Median
    """
    impute_methods = ['mice', 'knn', 'median']
    imputed_features, significantly_changed = impute_process(impute_methods,
                                                            data=raw_proteomics,
                                                            id=id_col,
                                                            feature_list=raw_proteomics.columns.tolist()[1:],  # exclude id column
                                                            fdr_method='bonferroni',
                                                            alpha=0.01)

    print(f"Imputation completed. {len(imputed_features)} features imputed and kept after K-S test selection.")
    print(f"Significantly changed features after imputation: {len(significantly_changed)}: {significantly_changed}")

    imputed_df = raw_proteomics[[id_col] + list(imputed_features.keys())].copy()  # keep id column and features that passed the threshold
    for f in imputed_features.keys():
        imputed_df[f] = imputed_features[f]

    features_after_impute = list(imputed_features.keys())
    print(f"Keeping {len(features_after_impute)} features after imputation")

    print(f"Data shape after imputation (including id): {imputed_df.shape}")


    """
    3. Variance filtering: remove features with low variance (bottom 25th percentile)
    """
    final_features, variances, variance_threshold = variance_filtering(imputed_df,
                                                                        features_after_impute,
                                                                        percentile=25)

    vf_df = imputed_df[[id_col] + final_features].copy()  # keep id column and features that passed the threshold
    print(f"Data shape after variance filtering (including id): {vf_df.shape}")


    vf_df.to_csv(save_dir / 'not_standardized.csv', index=False)

    if disease == 'CD':
        cd_feautres = final_features
    elif disease == 'UC':
        uc_features = final_features

    s_missingness[disease] = sample_missingness
    p_missingness[disease] = feature_missingness
    after_impute[disease] = features_after_impute
    vs[disease] = variances
    v_thresholds[disease] = variance_threshold

common_features = set(cd_feautres).intersection(set(uc_features))
print(f"Number of common features between CD and UC: {len(common_features)}")

cd_only_features = set(cd_feautres) - common_features
print(f"Number of features unique to CD: {len(cd_only_features)}")
print(f"{cd_only_features}")

uc_only_features = set(uc_features) - common_features
print(f"Number of features unique to UC: {len(uc_only_features)}")
print(f"{uc_only_features}")

final_features = list(common_features)

# sorted by name for consistency
sorted_features = sorted(final_features)

with open(PROJECT_ROOT / "data" / dataset / "preprocessed_v2" / 'final_features.txt', 'w') as f:
    for feature in sorted_features:
        f.write(f"{feature}\n")

for disease in ['CD', 'UC']:
    # load the not standardized data
    save_dir = PROJECT_ROOT / "data" / dataset / "preprocessed_v2" / disease
    vf_df = pd.read_csv(save_dir / 'not_standardized.csv')

    vf_df = vf_df[[id_col] + final_features].copy()  # keep id column and features that are common to both CD and UC

    print(f"Data shape after keeping only common features following varaince filtering for CD and UC (including id): {vf_df.shape}")

    """
    4. Standardization: Two separate methods: Z-score normalization and Inverse Normal Transformation
    """
    print(f"Standardizing data...")

    # z-score normalization
    z_scaled_df = z_score_normalization(vf_df, final_features)
    print(f"Data shape after z-score normalization (including id): {z_scaled_df.shape}")
    z_scaled_df.to_csv(save_dir / 'z_score_normalized.csv', index=False)

    # inverse normal transformation
    int_scaled_df = int_normalization(vf_df, final_features)
    print(f"Data shape after inverse normal transformation (including id): {int_scaled_df.shape}")
    int_scaled_df.to_csv(save_dir / 'inverse_normal_transformed.csv', index=False)

    print(f"Preprocessing completed. Processed data saved to {save_dir}")

    # create new metadata in preprocessed folder containing only samples that passed QC filtering
    metadata = load_metadata(dataset)
    metadata_filtered = metadata[metadata[id_col].isin(vf_df[id_col])]
    metadata_filtered.to_csv(save_dir / 'metadata_filtered.csv', index=False)

    """
    5. Batch Correction: ComBat
    """
    if dataset == 'ibdome':
        print(f"Applying ComBat batch correction on INT data...")
        # load metadata for batch correction
        metadata = load_metadata(dataset)
        merged_df = int_scaled_df.merge(metadata[[id_col, 'disease', 'dataset']], on=id_col, how='inner')
        ibdome_batch_mapping = {
            'ibdome_berlin': 0,
            'ibdome_erlangen': 1
        }
        # disease_mapping = {'CD': 0, 'UC': 1}

        batch_labels = merged_df['dataset'].map(ibdome_batch_mapping).values
        # disease_labels = merged_df['disease'].map(disease_mapping).values

        def combat_correction(df, features, batch_labels):
            """
            Apply ComBat batch correction to the data disease labels are used as covariates in the model.
            """
            from inmoose.pycombat import pycombat_norm
            # Prepare data for ComBat
            data = df[features].T  # transpose to have features as rows
            # covar_mod = pd.get_dummies(disease_labels, drop_first=True)

            # corrected_data = pycombat_norm(data, batch=batch_labels, covar_mod=covar_mod)
            corrected_data = pycombat_norm(data, batch=batch_labels)
            return corrected_data.T # transpose back to original shape (samples x features)

        combat_corrected_df = combat_correction(int_scaled_df, final_features, batch_labels)
        combat_corrected_df.insert(0, id_col, int_scaled_df[id_col])  # add id column back to the corrected dataframe
        combat_corrected_df.to_csv(save_dir / 'combat_corrected.csv', index=False)

    else:
        print(f"Skipping ComBat batch correction for dataset: {dataset}")

    def panel_hist(ax, data, threshold, xlabel, title, panel_label,
                    threshold_label, direction='above', unit='%'):
        sns.histplot(data, bins=50, kde=True, color=COLOR_MAIN, edgecolor='white',
                    linewidth=0.5, alpha=0.85, ax=ax)
        ax.axvline(threshold, color=COLOR_THRESHOLD, linestyle='--', linewidth=1.5,
                label=f'{threshold_label} = {threshold:.2f}{unit}')

        n_total = len(data)
        n_excluded = int((data > threshold).sum()) if direction == 'above' else int((data < threshold).sum())

        ax.set_xlabel(xlabel)
        ax.set_ylabel('Count')
        ax.set_title(title, loc='left')
        ax.legend(loc='upper right', frameon=False)
        ax.text(0.97, 0.80, f'({n_excluded}/{n_total} excluded)', transform=ax.transAxes,
                ha='right', va='top', fontsize=14, color=COLOR_THRESHOLD, style='italic')
        ax.text(-0.12, 1.12, panel_label, transform=ax.transAxes,
                fontsize=16, fontweight='bold', va='top', ha='right')


    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

    panel_hist(axes[0], s_missingness[disease].values * 100, 30.0,
            xlabel='Missingness (%)', title='Sample missingness',
            panel_label='A', threshold_label='QC Threshold\n', direction='above')

    panel_hist(axes[1], p_missingness[disease].values * 100, 30.0,
            xlabel='Missingness (%)', title='Protein missingness',
            panel_label='B', threshold_label='QC Threshold\n', direction='above')

    # convert variance dictionary to a list for plotting
    variances = [vs[disease][f] for f in after_impute[disease]]

    panel_hist(axes[2], variances, v_thresholds[disease],
            xlabel='Variance (after imputation)', title='Protein variance',
            panel_label='C', threshold_label='25th percentile\n', direction='below', unit='')

    fig.suptitle("Preprocessing Summary (QC, Imputation, Variance Filtering, Standardisation)", fontsize=16, fontweight='bold')
    fig.tight_layout()
    fig.savefig(figure_dir / 'qc_summary_panel.pdf')   # vector, for the manuscript/submission
    fig.savefig(figure_dir / 'qc_summary_panel.png')   # 300dpi raster, for quick previews/slides

    print("COMPLETE")