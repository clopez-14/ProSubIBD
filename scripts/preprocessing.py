"""
Preprocessing data for UK Biobank and IBDome
"""

from ibd.data import load_data
from ibd.preprocessing import (impute_process,
                               variance_filtering,
                               z_score_normalization,
                               int_normalization)
from ibd.config import PROJECT_ROOT
from ibd.plotting import set_style, COLOR_MAIN, COLOR_THRESHOLD

import matplotlib.pyplot as plt
import seaborn as sns
import os

set_style()

# load dataset
dataset = 'ibdome'


print(f"Preprocessing: {dataset}")
print(f"Project root: {PROJECT_ROOT}")
raw_proteomics = load_data(source = dataset, dataset='proteomics', raw =True)

id = 'subject_id'

figure_dir = f"{PROJECT_ROOT}/figures/{dataset}/preprocessing/"
save_dir = f"{PROJECT_ROOT}/data/{dataset}/preprocessed/"   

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
# plot histogram of sample missingness
plt.figure(figsize=(10, 6))
sns.histplot(sample_missingness, bins=30, kde=True)
plt.axvline(qc_threshold, color='red', linestyle='--', label=f'Missingness Threshold ({qc_threshold*100}%)')
plt.xlabel("Proportion of Missing Values")
plt.ylabel("Frequency")
plt.title("Distribution of Sample Missingness")
plt.savefig(f"{figure_dir}/sample_missingness.png")
plt.close()

# exclude features with >30% missing values
# remove id column from missingness calculation
ids = raw_proteomics['subject_id']
raw_proteomics = raw_proteomics.drop(columns=['subject_id'])
feature_missingness = raw_proteomics.isnull().mean(axis=0)
keep_idx = feature_missingness <= qc_threshold
raw_proteomics = raw_proteomics.loc[:, keep_idx]
# add id column back to the dataframe
raw_proteomics.insert(0, 'subject_id', ids)


print(f"Shape after feature QC filtering: {raw_proteomics.shape}")

# plot histogram of feature missingness
plt.figure(figsize=(10, 6))
sns.histplot(feature_missingness, bins=30, kde=True)
plt.axvline(qc_threshold, color='red', linestyle='--', label=f'Missingness Threshold ({qc_threshold*100}%)')
plt.xlabel("Proportion of Missing Values")
plt.ylabel("Frequency")
plt.title("Distribution of Feature Missingness")
plt.savefig(f"{figure_dir}/feature_missingness.png")
plt.close()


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

print(f"Data shape after imputation: {imputed_df.shape}")

"""
3. Variance filtering: remove features with low variance (bottom 25th percentile)
"""
final_features, variances, variance_threshold = variance_filtering(imputed_df,
                                                                    features_after_impute,
                                                                    percentile=25)
vf_df = imputed_df[['subject_id'] + final_features].copy()  # keep id column and features that passed the threshold
print(f"Data shape after variance filtering: {vf_df.shape}")

# plot histogram of variances
plt.figure(figsize=(10, 6))
sns.histplot(variances, bins=30, kde=True)
plt.axvline(variance_threshold, color='red', linestyle='--', label=f'Variance Threshold (25th Percentile)')
plt.xlabel("Variance")
plt.ylabel("Frequency")
plt.title("Distribution of Feature Variances")
plt.savefig(f"{figure_dir}/feature_variances.png")
plt.close()

vf_df.to_csv(save_dir + 'not_standardised.csv', index=False)

"""
4. Standardization: Two separate methods: Z-score normalization and Inverse Normal Transformation
"""
print(f"Standardizing data...")

# z-score normalization
z_scaled_df = z_score_normalization(vf_df, final_features)
z_scaled_df.insert(0, 'subject_id', vf_df['subject_id'])  # add id column back to the scaled dataframe
print(f"Data shape after z-score normalisation: {z_scaled_df.shape}")
z_scaled_df.to_csv(save_dir + 'z_score_normalised.csv', index=False)

# inverse normal transformation
int_scaled_df = int_normalization(vf_df, final_features)
print(f"Data shape after inverse normal transformation: {int_scaled_df.shape}")
int_scaled_df.to_csv(save_dir + 'inverse_normal_transformed.csv', index=False)

print(f"Preprocessing completed. Processed data saved to {save_dir}")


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

fig.tight_layout()
fig.savefig(f"{figure_dir}/qc_summary_panel.pdf")   # vector, for the manuscript/submission
fig.savefig(f"{figure_dir}/qc_summary_panel.png")   # 300dpi raster, for quick previews/slides