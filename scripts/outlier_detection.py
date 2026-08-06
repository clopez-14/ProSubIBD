# internal imports
from ibd.config import SEED, set_seed, PROJECT_ROOT
from ibd.data import load_data

# external imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler    
from sklearn.covariance import MinCovDet
from sklearn.ensemble import IsolationForest
from scipy.stats import chi2

import seaborn as sns

set_seed()

# compute mahalanobis distance
def robust_mahalanobis_outliers(data, support_fraction=0.9, confidence_level=0.99, type='chisq'):
    mcd = MinCovDet(support_fraction=support_fraction,random_state=SEED).fit(data)
    mahalanobis_distances = mcd.mahalanobis(data) # returns squared Mahalanobis distances

    # top 0.1% as anomalies
    if type == 'chisq':
        threshold = chi2.ppf(confidence_level, data.shape[1])  # 99% confidence level
    elif type == 'percentile':
        threshold = np.percentile(mahalanobis_distances, confidence_level * 100)  # 99th percentile
    else:
        raise ValueError("Invalid type. Use 'chisq' or 'percentile'.")
    outliers = mahalanobis_distances > threshold
    print(f"Total outliers detected by robust Mahalanobis: {outliers.sum()}/{data.shape[0]}")
    return outliers

# isolation forest
def isolation_forest_outliers(data, contamination=0.01):
    # top 1% as anomalies
    iso_forest = IsolationForest(contamination=contamination, random_state=SEED)
    outliers = iso_forest.fit_predict(data)  # -1 for outliers, 1 for inliers
    data = pd.DataFrame(data)
    data['outliers'] = outliers
    print(f"Total outliers detected by Isolation Forest: {(outliers == -1).sum()}/{data.shape[0]}")
    return data

def outlier_method(data, support_fraction=0.9, confidence_level=0.99, type='chisq', contamination=0.01):
    # return outliers detected by both methods only
    outliers_robust = robust_mahalanobis_outliers(data, support_fraction=support_fraction, confidence_level=confidence_level, type=type)
    isolation_data = isolation_forest_outliers(data, contamination=contamination)
    outliers_both = outliers_robust & (isolation_data['outliers'] == -1)

    print(f"Total outliers detected by both methods: {outliers_both.sum()}/{data.shape[0]}")
    return outliers_both

# function for plotting PCA with outliers highlighted
def plot_pca_with_outliers(data, label, outliers, title, save_path):
    pca = PCA(n_components=2, random_state=SEED)
    pca_result = pca.fit_transform(data)

    plt.figure(figsize=(10, 6))
    # plot inlier with hue y
    sns.scatterplot(x=pca_result[~outliers, 0], y=pca_result[~outliers, 1], hue=label[~outliers])
    # plot outliers in red
    sns.scatterplot(x=pca_result[outliers, 0], y=pca_result[outliers, 1], color='Black', label='Outliers', s=50, marker='X')
    plt.title(title)
    plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%})')
    plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%})')
    plt.legend()

    if save_path is not None:
        plt.savefig(save_path, format='png', dpi=300, bbox_inches='tight')


if __name__ == "__main__":
    dataset = 'ibdome'  
    id_col = "subject_id"
    disease_col = 'disease'

    print(f"Running outlier detection for {dataset} dataset")
    metadata = load_data(dataset, "metadata", raw=True)
    outlier_ids = None

    # Load Raw Proteomics Data (first-time samples)
    raw_proteomics = load_data(dataset, "proteomics", raw=True)

    all_proteins = raw_proteomics.columns[1:]  # exclude 'id' column
    # seelct only columns with no missing values
    raw_proteomics = raw_proteomics.dropna(axis=1)
    complete_proteins = raw_proteomics.columns[1:]  # exclude 'id' column

    # scale
    scaler = StandardScaler()
    raw_scaled = scaler.fit_transform(raw_proteomics[complete_proteins])

    # align with metadata
    metadata = metadata.set_index('subject_id').loc[raw_proteomics['subject_id']].reset_index()
    y = metadata['disease']

    print(f"Raw scaled shape: {raw_scaled.shape}")

    raw_outliers = outlier_method(raw_scaled, 
                                    support_fraction=0.95, confidence_level=0.95, type='chisq', 
                                    contamination=0.01)

    # add outlier columns to raw fts proteins
    raw_proteomics['outliers'] = raw_outliers
    mask = raw_proteomics['outliers'] == True

    outlier_ids = raw_proteomics.loc[mask, 'subject_id']
    outlier_diagnoses = metadata[metadata['subject_id'].isin(outlier_ids)]['disease'].value_counts()

    print(f"Total outliers detected by both robust Mahalanobis and Isolation Forest BEFORE processing: {raw_outliers.sum()}/{raw_scaled.shape[0]}")
    print(f"Outliers detected by both robust Mahalanobis and Isolation Forest:")
    print(f"Outlier IDs: {outlier_ids.tolist()}")
    print(f"Outliers by diagnosis:\n{outlier_diagnoses} \n\n")

    save_dir = PROJECT_ROOT / "figures" / dataset / "outlier_detection" 
    plot_pca_with_outliers(raw_scaled, y, raw_outliers, 
                           "IBDome Raw Proteomics PCA Projection with Outliers", 
                           save_dir / "raw_pca_outliers.png")





    # for after imputation - ukbb is only after imputation, since all columns have missing values
    processed_proteomics = load_data(dataset, "proteomics", raw=False)

    merged_proteomics = processed_proteomics.merge(metadata[[id_col, disease_col]], on=id_col, how='inner')

    labels = merged_proteomics[disease_col]
    features = merged_proteomics.drop(columns=[id_col, disease_col])

    # already scaled
    outliers = outlier_method(features,
                                support_fraction=0.95, confidence_level=0.95, type='chisq', 
                                contamination=0.01)

    dataset_str = "IBDome"

    plot_pca_with_outliers(features, labels, outliers,
                           f"{dataset_str} Processed Proteomics PCA Projection with Outliers", 
                           save_dir / "processed_pca_outliers.png")

    after_processing_outliers = merged_proteomics.loc[outliers, id_col]
    after_processing_diseases = merged_proteomics[merged_proteomics[id_col].isin(after_processing_outliers)][disease_col].value_counts()
    print(f"Outliers detected by both robust Mahalanobis and Isolation Forest AFTER processing:")
    print(f"Outlier IDs: {after_processing_outliers.tolist()}")
    print(f"Outliers by diagnosis:\n{after_processing_diseases} \n\n")

    if outlier_ids is not None:
        print(f"Outliers detected by both robust Mahalanobis and Isolation Forest BEFORE and AFTER processing:")
        intersected_outliers = set(outlier_ids.tolist()).intersection(set(after_processing_outliers.tolist()))
        print(f"Intersected Outlier IDs: {intersected_outliers}")
        # diseases
        intersected_diseases = merged_proteomics[merged_proteomics[id_col].isin(intersected_outliers)][disease_col].value_counts()
        print(f"Intersected Outliers by diagnosis:\n{intersected_diseases} \n\n")

    else:
        print(f"Cannot compare outliers before and after processing for {dataset} dataset since no outliers were detected before processing.")
        