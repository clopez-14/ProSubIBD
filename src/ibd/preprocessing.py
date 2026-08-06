from ibd.config import SEED, set_seed

from sklearn.experimental import enable_iterative_imputer # noqa
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from scipy.stats import ks_2samp
from statsmodels.stats.multitest import multipletests

from sklearn.preprocessing import StandardScaler

# for inverse normal transformation
from scipy.stats import rankdata, norm

# for supplementary plots
import matplotlib.pyplot as plt
import seaborn as sns

import pandas as pd
import numpy as np


set_seed()

def exclusion_criteria(data: pd.DataFrame, feature_list: list, missing_threshold: float) -> list:
    """
    Function to exclude features based on missingness threshold.

    Parameters:
    data (pd.DataFrame): Dataframe containing the features.
    feature_list (list): List of features to check for missingness.
    missing_threshold (float): Threshold for missingness. Features with missingness above this threshold will be excluded.

    Returns:
    list: List of features that pass the exclusion criteria.
    """
    # computing missingness for each feature
    missingness = {f: data[f].isnull().mean() for f in feature_list}

    included_features = [f for f, m in missingness.items() if m <= missing_threshold]
    return included_features


# function for imputation method selection based on k-s test
def impute_process(methods: list, data: pd.DataFrame, id: str, feature_list: list, fdr_method: str, alpha: float = 0.01):
    """
    Function to perform imputation on a list of features using specified methods and select the best method
    based on the Kolmogorov-Smirnov test.
    """
    if len(methods) == 0:
        raise ValueError("No imputation methods provided.")
    
    expected_methods = {'mice', 'knn', 'median', 'mean'}
    if not set(methods).issubset(expected_methods):
        raise ValueError(f"Invalid imputation methods provided. Expected methods are: {expected_methods}")
    
    if 'mice' in methods:
        print("WARNING: Kernel may die if using MICE")

    print(f"Performing imputation using methods: {methods} for {len(feature_list)} features\n")

    print(f"Selecting the method with the lowest K-S statistic for each feature\n")

    # for each method, perform imputation and store the results in a dictionary
    imputed_dfs = {} # stores the imputed dataframes for each method
    for method in methods:
        if method == 'mice':
            imputer = IterativeImputer(max_iter=10, random_state=SEED)
            imputed_dfs[method] = pd.DataFrame(imputer.fit_transform(data[feature_list]),
                                               columns=feature_list,
                                               index=data.index)
        elif method == 'knn':
            imputer = KNNImputer(n_neighbors=5)
            imputed_dfs[method] = pd.DataFrame(imputer.fit_transform(data[feature_list]),
                                               columns=feature_list,
                                               index=data.index)
            
        elif method == 'median':
            imputer = SimpleImputer(strategy='median')
            imputed_dfs[method] = pd.DataFrame(imputer.fit_transform(data[feature_list]),
                                               columns=feature_list,
                                               index=data.index)
        elif method == 'mean':
            imputer = SimpleImputer(strategy='mean')
            imputed_dfs[method] = pd.DataFrame(imputer.fit_transform(data[feature_list]),
                                               columns=feature_list,
                                               index=data.index)


    best_pvals = {} # stores best p-values for each feature
    best_methods = {} # stores best methods for each feature

    imputed_features = {} # stores the imputed features for each feature

    # for each feature, perform k-s test between original and imputed values for each method
    # select the method with the highest p-value (least significant difference)
    for f in feature_list:
        na_index = data[f].isnull() # index of missing values for the feature
        missing_rate = na_index.mean() # missing rate for the feature

        original_values = data[f].dropna()
        p_values = {} # stores p-values for each method for the current feature
        ks_statistic = {} # stores k-s statistic for each method for the current feature

        # perform k-s test for each imputation method and store the p-values
        for method, imputed_df in imputed_dfs.items():
            # if there is enough missing values, only test the imputed values for the feature
            if missing_rate > 0.15:
                # test imputed values only
                imputed_only = imputed_df[f].loc[na_index]
                stat, p = ks_2samp(original_values, imputed_only)
            else:
                # fallback to test all values (original + imputed) 
                stat, p = ks_2samp(original_values, imputed_df[f]) 
        
            p_values[method] = p
            ks_statistic[method] = stat

        # choose min ks-statistic (least difference) as the best method for the feature
        # order of preference in case of tie: mice > knn > median > mean
        # since they are added to imputed_dfs in that order, min will return the first occurrence of the minimum value
        best_method = min(ks_statistic, key=ks_statistic.get) 
        
        best_methods[f] = best_method
        best_pvals[f] = p_values[best_method] # store the best p-value 

        # store the imputed feature values for the best method
        imputed_features[f] = imputed_dfs[best_method][f]

    # print the number of times each method was selected as the best method
    method_counts = {method: list(best_methods.values()).count(method) for method in methods}
    print(f"Best imputation method counts: {method_counts}\n")

    # fdr correction
    pvals_array = np.array(list(best_pvals.values())) # convert p-values to numpy array for fdr correction
    print(f"Performing FDR correction using {fdr_method}, alpha = {alpha}")
    reject, pvals_corrected, _, _ = multipletests(pvals_array, 
                                                  alpha=alpha, 
                                                  method=fdr_method)

    # flag features that have significantly changed in distribution following imputation
    significantly_changed = [f for f, r in zip(best_pvals.keys(), reject) if r]

    print(f"At alpha={alpha}, {len(significantly_changed)} features have significantly changed in distribution following imputation")
    print(f"Keeping {len(feature_list) - len(significantly_changed)} features after imputation.")

    # remove features that have significantly changed from the imputed_features dictionary
    imputed_features = {f: df for f, df in imputed_features.items() if f not in significantly_changed}

    df = data[[id] + list(imputed_features.keys())].copy() # keep id column and features that passed the threshold
    for f in imputed_features.keys():
        df[f] = imputed_features[f]

    return imputed_features, significantly_changed

def variance_filtering(data: pd.DataFrame, feature_list: list, percentile: int = 25) -> list:
    """
    Function to filter features based on variance threshold.

    Parameters:
    data (pd.DataFrame): Dataframe containing the features.
    feature_list (list): List of features to check for variance.
    percentile (int): Percentile for variance threshold. Features with variance below this threshold will be excluded.
    """
    # computes variances
    variances = {f: data[f].var() for f in feature_list}
    print(f"Computed variances for {len(feature_list)} features")
    print(f"Applying threshold at {percentile}th percentile.")

    # threshold = percentile of variances
    variance_threshold = np.percentile(list(variances.values()), percentile)
    print(f"Variance threshold: {variance_threshold:.4f}")

    # filter features based on variance threshold
    filtered_features = [f for f, v in variances.items() if v >= variance_threshold]
    print(f"Keeping {len(filtered_features)} out of {len(feature_list)}") # should be 75% if percentile=25

    return filtered_features, variances, variance_threshold

def int_normalization(data: pd.DataFrame, features: list) -> pd.DataFrame:
    int_data = data.copy()
    for feature in features:
        ranks = rankdata(int_data[feature])
        int_data[feature] = norm.ppf((ranks - 0.5) / len(ranks))
    return int_data

def z_score_normalization(data: pd.DataFrame, features: list) -> pd.DataFrame:
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data[features])
    scaled_df = pd.DataFrame(scaled_data, columns=features, index=data.index)
    return scaled_df

def full_preprocessing(data: pd.DataFrame,
                       id: str = 'id',
                       missing_threshold: float = 0.3,
                       impute_methods: list = ['mice', 'knn', 'median', 'mean'],
                       fdr_method: str = 'fdr_bh',
                       alpha: float = 0.01,
                        variance_percentile: int = 25,
                        save_dir: str = '/rds/homes/c/cxl1251/thesis_project/data/',
                        figure_dir: str = './figures/') -> list:
    
    """
    Full preprocessing pipeline for the data.
    """
    print(f"Original data shape: {data.shape}")

    # Exclude Samples with 30% or more missing values
    sample_missingness = data.isnull().mean(axis=1)
    data = data[sample_missingness < missing_threshold]

    # plot histogram of sample missingness
    plt.figure(figsize=(10, 6))
    sns.histplot(sample_missingness, bins=30, kde=True)
    plt.title('Histogram of Sample Missingness')
    plt.xlabel('Proportion of Missing Values')
    plt.ylabel('Frequency')
    plt.axvline(missing_threshold, color='red', linestyle='dashed', linewidth=1, label=f'Threshold = {missing_threshold}')
    plt.legend()
    plt.savefig(figure_dir + 'sample_missingness_histogram.png')
    plt.close()

    # Exclude features with missingness above threshold
    feature_list = data.columns[1:] # exclude id column from feature list
    feature_list = exclusion_criteria(data, feature_list, missing_threshold)

    # plot histogram of feature missingness
    feature_missingness = data[feature_list].isnull().mean()
    plt.figure(figsize=(10, 6))
    sns.histplot(feature_missingness, bins=30, kde=True)
    plt.title('Histogram of Feature Missingness')
    plt.xlabel('Proportion of Missing Values')
    plt.ylabel('Frequency')
    plt.axvline(missing_threshold, color='red', linestyle='dashed', linewidth=1, label=f'Threshold = {missing_threshold}')
    plt.legend()
    plt.savefig(figure_dir + 'feature_missingness_histogram.png')
    plt.close()

    data = data[[id] + feature_list].copy() # keep id column and features that passed the threshold
    
    # print shape after missingness filtering
    print(f"Data shape after missingness filtering: {data.shape}")
    
    # Imputation
    print(f"Imputing data...")
    imputed_features, significantly_changed = impute_process(impute_methods,
                                                            data,
                                                            id,
                                                            feature_list,
                                                            fdr_method=fdr_method,
                                                            alpha=alpha)
    
    imputed_df = data[[id] + list(imputed_features.keys())].copy() # keep id column and features that passed the threshold
    for f in imputed_features.keys():
        imputed_df[f] = imputed_features[f]

    final_features = list(imputed_features.keys())
    print(f"Keeping {len(final_features)} features after imputation.")

    print(f"Data shape after imputation: {imputed_df.shape}")

    # Variance filtering
    print(f"Variance filtering...")
    final_features, variances, variance_threshold = variance_filtering(imputed_df, 
                                                                            final_features, 
                                                                            percentile=variance_percentile)

    vf_df = imputed_df[[id] + final_features].copy() # keep id column and features that passed the threshold
    print(f"Data shape after variance filtering: {vf_df.shape}")


    # Saving before normalisation
    vf_df.to_csv(save_dir + 'not_normalised.csv', index=False)

    # Normalisation
    print(f"Normalising data...")

    # Z-score normalisation
    z_scaled_df = z_score_normalization(vf_df, final_features)
    z_scaled_df.insert(0, id, vf_df[id]) # add id column back to the scaled dataframe
    
    print(f"Data shape after z-score normalisation: {z_scaled_df.shape}")
    print(f"Saving z-score normalised data to {save_dir + 'z_score_normalised.csv'}")
    z_scaled_df.to_csv(save_dir + 'z_score_normalised.csv', index=False)

    # Inverse normal transformation
    int_scaled_df = int_normalization(vf_df, final_features)
    print(f"Data shape after inverse normal transformation: {int_scaled_df.shape}")
    print(f"Saving inverse normal transformed data to {save_dir + 'inverse_normal_transformed.csv'}")
    int_scaled_df.to_csv(save_dir + 'inverse_normal_transformed.csv', index=False)

    return [vf_df, z_scaled_df, int_scaled_df]
