"""
Preprocessing data for UK Biobank and IBDome
"""

from ibd.data import load_proteomics, load_metadata, load_data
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
dataset = 'ibdome'


print(f"Preprocessing: {dataset}")
print(f"Project root: {PROJECT_ROOT}")
raw_proteomics = load_data(source=dataset, dataset='proteomics', raw=True)

id = 'subject_id'

figure_dir = PROJECT_ROOT /"figures"/ dataset / "preprocessing"
save_dir = PROJECT_ROOT / "data" / dataset / "preprocessed"   

# ensure directories exist
os.makedirs(figure_dir, exist_ok=True)
os.makedirs(save_dir, exist_ok=True)

print(f"Project root: {PROJECT_ROOT}")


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
ids = raw_proteomics['subject_id']
raw_proteomics = raw_proteomics.drop(columns=['subject_id'])
feature_missingness = raw_proteomics.isnull().mean(axis=0)
keep_idx = feature_missingness <= qc_threshold
raw_proteomics = raw_proteomics.loc[:, keep_idx]
# add id column back to the dataframe
raw_proteomics.insert(0, 'subject_id', ids)


print(f"Shape after feature QC filtering (including id): {raw_proteomics.shape}")

"""
2. Imputation: MICE, KNN, Median
"""
impute_methods = ['mice', 'knn', 'median']
imputed_features, significantly_changed = impute_process(impute_methods,
                                                        data=raw_proteomics,
                                                        id='subject_id',
                                                        feature_list=raw_proteomics.columns.tolist()[1:],  # exclude id column
                                                        fdr_method='bonferroni',
                                                        alpha=0.01)

print(f"Imputation completed. {len(imputed_features)} features imputed and kept after K-S test selection.")
print(f"Significantly changed features after imputation: {len(significantly_changed)}: {significantly_changed}")

imputed_df = raw_proteomics[['subject_id'] + list(imputed_features.keys())].copy()  # keep id column and features that passed the threshold
for f in imputed_features.keys():
    imputed_df[f] = imputed_features[f]

features_after_impute = list(imputed_features.keys())
print(f"Keeping {len(features_after_impute)} features after imputation")

print(f"Data shape after imputation (including id): {imputed_df.shape}")

"""
3. Batch correction: None, ComBat, Median Centering
"""

def identity_correction(df, features, batch_labels, disease_labels):
    """
    Identity function for batch correction (no correction).
    """
    return df[features].copy()  # return a copy of the features without any changes

def combat_correction(df, features, batch_labels, disease_labels):
    """
    Apply ComBat batch correction to the data disease labels are used as covariates in the model.
    """
    from inmoose.pycombat import pycombat_norm
    # Prepare data for ComBat
    data = df[features].T  # transpose to have features as rows
    covar_mod = pd.get_dummies(disease_labels, drop_first=True)

    corrected_data = pycombat_norm(data, batch=batch_labels, covar_mod=covar_mod)
    return corrected_data.T # transpose back to original shape (samples x features)

def median_centering_correction(df, features, batch_labels, disease_labels):
    """
    Apply median centering batch correction to the data.
    """
    corrected_df = df[features].copy()
    unique_batches = np.unique(batch_labels)
    
    for batch in unique_batches:
        mask = batch_labels == batch
        batch_median = corrected_df.loc[mask, features].median()
        corrected_df.loc[mask, features] -= batch_median  # subtract the batch median from each feature in that batch

    return corrected_df

correction_methods = {
    'uncorrected': identity_correction,
    'combat': combat_correction,
    'median_centering': median_centering_correction
}

# new batch_labels and disease_labels for batch correction following imputation
metadata = load_metadata(dataset)
merged_df = imputed_df.merge(metadata[['subject_id', 'disease', 'dataset']], on='subject_id', how='inner')
ibdome_batch_mapping = {
    'ibdome_berlin': 0,
    'ibdome_erlangen': 1
}
disease_mapping = {'CD': 0, 'UC': 1}
batch_labels = merged_df['dataset'].map(ibdome_batch_mapping).values
disease_labels = merged_df['disease'].map(disease_mapping).values

corrected_data = {}

for method, fn in correction_methods.items():
        print(f"Applying batch correction method: {method}")
        corrected_df = fn(imputed_df, features_after_impute, batch_labels, disease_labels)
        corrected_df.insert(0, 'subject_id', imputed_df['subject_id'])  # add id column back to the corrected dataframe
        corrected_df.insert(1, 'disease', disease_labels)  # add disease column back to the corrected dataframe
        corrected_df.insert(2, 'dataset', batch_labels)  # add dataset column back to the corrected dataframe
        corrected_data[method] = corrected_df
        print(f"Data shape after {method} batch correction: {corrected_df.shape}")


for method, corrected_df in corrected_data.items():
     for disease in ['CD', 'UC']:
        d_num = disease_mapping[disease]
        disease_df = corrected_df[corrected_df['disease'] == d_num].copy()
        disease_df = disease_df.drop(columns=['disease', 'dataset'])  # drop disease and dataset columns before saving
        features_after_impute = disease_df.columns.tolist()[1:]  # exclude id column

        final_features, variances, variance_threshold = variance_filtering(disease_df,
                                                                            features_after_impute,
                                                                            percentile=25)
        vf_df = disease_df[['subject_id'] + final_features].copy()  # keep id column and features that passed the threshold
        print(f"[{method} | {disease}] Data shape after variance filtering (including id): {vf_df.shape}")

        z_scaled_df = z_score_normalization(vf_df, final_features) # no need to add id column back, already present
        int_scaled_df = int_normalization(vf_df, final_features) # no need to add id column back, already present

        disease_method_dir = PROJECT_ROOT / "data" / dataset / "preprocessed" / disease / method
        os.makedirs(disease_method_dir, exist_ok=True)
        vf_df.to_csv(disease_method_dir / 'not_standardized.csv', index=False)
        z_scaled_df.to_csv(disease_method_dir / 'z_score_normalized.csv', index=False)
        int_scaled_df.to_csv(disease_method_dir / 'inverse_normal_transformed.csv', index=False)

        print(f"Saved {method} batch corrected data for {disease} to {disease_method_dir}")

"""
3. Variance filtering: remove features with low variance (bottom 25th percentile)
"""
final_features, variances, variance_threshold = variance_filtering(imputed_df,
                                                                    features_after_impute,
                                                                    percentile=25)
vf_df = imputed_df[['subject_id'] + final_features].copy()  # keep id column and features that passed the threshold
print(f"Data shape after variance filtering (including id): {vf_df.shape}")


vf_df.to_csv(save_dir / 'not_standardized.csv', index=False)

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

"""
5. Batch Correction: ComBat
"""
print(f"Applying ComBat batch correction on INT data...")
# load metadata for batch correction
metadata = load_metadata(dataset)
merged_df = int_scaled_df.merge(metadata[['subject_id', 'disease', 'dataset']], on='subject_id', how='inner')
ibdome_batch_mapping = {
    'ibdome_berlin': 0,
    'ibdome_erlangen': 1
}
disease_mapping = {'CD': 0, 'UC': 1}

batch_labels = merged_df['dataset'].map(ibdome_batch_mapping).values
disease_labels = merged_df['disease'].map(disease_mapping).values

combat_corrected_df = combat_correction(int_scaled_df, final_features, batch_labels, disease_labels)
combat_corrected_df.insert(0, 'subject_id', int_scaled_df['subject_id'])  # add id column back to the corrected dataframe
combat_corrected_df.to_csv(save_dir / 'combat_corrected.csv', index=False)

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

panel_hist(axes[0], sample_missingness.values * 100, 30.0,
           xlabel='Missingness (%)', title='Sample missingness',
           panel_label='A', threshold_label='QC Threshold\n', direction='above')

panel_hist(axes[1], feature_missingness.values * 100, 30.0,
           xlabel='Missingness (%)', title='Protein missingness',
           panel_label='B', threshold_label='QC Threshold\n', direction='above')

# convert variance dictionary to a list for plotting
variances = [variances[f] for f in features_after_impute]

panel_hist(axes[2], variances, variance_threshold,
           xlabel='Variance (after imputation)', title='Protein variance',
           panel_label='C', threshold_label='25th percentile\n', direction='below', unit='')

fig.suptitle("Preprocessing Summary (QC, Imputation, Variance Filtering, Standardisation)", fontsize=16, fontweight='bold')
fig.tight_layout()
fig.savefig(figure_dir / 'qc_summary_panel.pdf')   # vector, for the manuscript/submission
fig.savefig(figure_dir / 'qc_summary_panel.png')   # 300dpi raster, for quick previews/slides