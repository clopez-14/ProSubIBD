"""
We train supervised classifiers to predict subtype membership from a minimal set of proteins 

'Important' proteins are identified using L1-regularized logistic regression and Boruta feature selection with Random Forest.

We then cross-reference the selected proteins with those identified as significant by limma differential expression analysis to assess concordance between the two approaches.

"""
from ibd.config import SEED, PROJECT_ROOT, set_seed
from ibd.data import load_data, extract_subset
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from boruta import BorutaPy
from sklearn.model_selection import (StratifiedKFold, 
                                     cross_val_score, 
                                     GridSearchCV, 
                                     RandomizedSearchCV,
                                     train_test_split)
from sklearn.metrics import roc_auc_score, average_precision_score
import shap
import matplotlib.pyplot as plt

import pandas as pd

import numpy as np

# for boruta feature selection since version requires old np version
for alias, builtin in [('int', int), ('float', float), ('bool', bool)]:
    if not hasattr(np, alias):
        setattr(np, alias, builtin)

set_seed()

def _tune_l1(
        X_train:np.ndarray,
        y_train:np.ndarray,
        cv: StratifiedKFold
) -> pd.DataFrame:
    """
    Use GridSearchCV to tune the regularization strength of L1-regularized logistic regression

    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED) # ensure both L1 LR and Boruta RF use the same CV splits for fair comparison

    lr_grid = {'C': np.logspace(-3, 2, 25) # 0.001 to 100, 25 values
    }
    lr_grid_search = GridSearchCV(LogisticRegression(l1_ratio=1.0, solver='liblinear', random_state=SEED, max_iter=1000), 
                               lr_grid, cv=cv, scoring='roc_auc', n_jobs=-1)
    lr_grid_search.fit(X_train, y_train)

    best_C = lr_grid_search.best_params_['C']

    # get the mean and std AUC for the best model
    mean_auc = lr_grid_search.best_score_
    std_auc = lr_grid_search.cv_results_['std_test_score'][lr_grid_search.best_index_]

    print(f"Best C for L1-regularized logistic regression: {best_C}")
    print(f"Best model metrics AUC: {mean_auc:.4f} +/-  {std_auc:.4f}")

    return best_C

def _extract_l1_panel(
        features:np.ndarray,
        labels:np.ndarray,
        feature_names:list,
        inner_cv: StratifiedKFold,
) -> pd.DataFrame:
    """
    Use L1-regularized logistic regression to identify the minimal set of features that can classify subtypes

    Returns a dataframe with the coefficients for each feature at the specified regularization strength
    """

    best_C = _tune_l1(features, labels, inner_cv)

    C_values = np.logspace(np.log10(best_C) - 1, np.log10(best_C) + 1, 5) # 5 values around best_C

    panel_results = []
    for c in C_values:
        clf = LogisticRegression(l1_ratio=1.0,  # for pure L1 regularization
                                 solver='liblinear',
                                 C=c,
                                 random_state=SEED,
                                 max_iter=1000)

        clf.fit(features, labels)

        # proteins with non-zero coefficients are considered important for classification
        non_zero_mask = clf.coef_[0] != 0
        non_zero_features = np.array(feature_names)[non_zero_mask]

        auc_scores = cross_val_score(clf, features, labels, cv=inner_cv, scoring='roc_auc', n_jobs=-1)

        panel_results.append({
            'C': c,
            'num_features': len(non_zero_features),
            'selected_features': non_zero_features,
            'mean_auc': np.mean(auc_scores),
            'std_auc': np.std(auc_scores)
        })

    panel_results_df = pd.DataFrame(panel_results)

    best_auc_idx = panel_results_df['mean_auc'].idxmax()
    best_std_auc = panel_results_df.loc[best_auc_idx, 'std_auc']

    # select panel with AUC within 1 std of the best AUC and with the fewest features
    selected_row = panel_results_df[(panel_results_df['mean_auc'] >= panel_results_df['mean_auc'].max() - best_std_auc)].sort_values(by='num_features').iloc[0]
    selected_features = selected_row['selected_features']
    selected_C = selected_row['C']
    return selected_features, selected_C

def _tune_rf(
        X_train:np.ndarray,
        y_train:np.ndarray,
        cv: StratifiedKFold
) -> pd.DataFrame:
    """
    Use GridSearchCV to tune the number of estimators for Random Forest with Boruta feature selection

    """
    rf_grid = {'n_estimators': [100, 200, 500],
               'max_depth': [None, 5, 10],
               'min_samples_split': [2, 5, 10],
               'min_samples_leaf': [1, 2, 4],
               'max_features': ['sqrt', 'log2', None]
    }
    rf_grid_search = RandomizedSearchCV(RandomForestClassifier(random_state=SEED, n_jobs=-1), 
                                      rf_grid, cv=cv, scoring='roc_auc', n_jobs=-1, n_iter=20, random_state=SEED)

    best_params = rf_grid_search.fit(X_train, y_train).best_params_
    best_auc = rf_grid_search.best_score_
    std_auc = rf_grid_search.cv_results_['std_test_score'][rf_grid_search.best_index_]
    print(f"Best params for Random Forest: {best_params}")
    print(f"Best AUC for Random Forest: {best_auc:.4f} +/- {std_auc:.4f}")
    return best_params

def nested_cv(
    X_train: np.ndarray,
    y_train: np.ndarray,
    protein_list: list,
    dataset: str,
    disease: str
):
    """
    Run nested cross-validation to tune hyperparameters and extract minimal feature panels for both L1-regularized logistic regression and Random Forest with Boruta feature selection
    """

    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    outer_fold_splits = list(outer_cv.split(X_train, y_train))
    outer_results = []

    for fold_idx, (train_index, test_index) in enumerate(outer_fold_splits):
        print(f"Outer fold {fold_idx + 1}/{outer_cv.get_n_splits()}")
        outer_X_train, outer_X_test = X_train[train_index], X_train[test_index]
        outer_y_train, outer_y_test = y_train[train_index], y_train[test_index]

        # ensure both L1 LR and Boruta RF use the same CV splits for fair comparison
        inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

        # tune L1-regularized logistic regression
        print(f"Tuning L1-regularized logistic regression...")
        l1_features, l1_C = _extract_l1_panel(outer_X_train, outer_y_train, protein_list, inner_cv)
        l1_feature_idx = [protein_list.index(f) for f in l1_features]
        l1_selection_counts[l1_feature_idx] += 1
        l1_X_train = outer_X_train[:, l1_feature_idx]
        # re-run L1-regularized logistic regression with the best C to get the final model and coefficients
        print(f"Evaluating L1-regularized logistic regression with best C and selected panel...")
        clf = LogisticRegression(l1_ratio=1.0,  # for pure L1 regularization
                                 solver='liblinear',
                                 C=l1_C,
                                 random_state=SEED,
                                 max_iter=1000)
        clf.fit(l1_X_train, outer_y_train)
        l1_coefficients = clf.coef_[0]
        l1_test_auc = roc_auc_score(outer_y_test, clf.predict_proba(outer_X_test[:, l1_feature_idx])[:, 1])
        l1_test_ap = average_precision_score(outer_y_test, clf.predict_proba(outer_X_test[:, l1_feature_idx])[:, 1])
        print(f"L1-regularized logistic regression test AUC: {l1_test_auc:.4f} | test AP: {l1_test_ap:.4f}")

        outer_results.append({
            'dataset': dataset,
            'disease': disease,
            'outer_fold': fold_idx,
            'method': 'L1-LR',
            'num_features': len(l1_features),
            'test_auc': l1_test_auc,
            'test_ap': l1_test_ap,
        })

        # tune Random Forest with Boruta feature selection
        print(f"Starting Boruta feature selection with Random Forest...")
        print(f"Tuning RF...")
        best_rf_params = _tune_rf(outer_X_train, outer_y_train, inner_cv)
        rf = RandomForestClassifier(**best_rf_params, 
                                    random_state=SEED, n_jobs=-1)
        print(f"Using boruta feature selection with tuned RF...")
        boruta_selector = BorutaPy(rf, 
                                   n_estimators='auto', 
                                   random_state=SEED,
                                   max_iter=100)
        boruta_selector.fit(outer_X_train, outer_y_train)
        boruta_features = np.array(protein_list)[boruta_selector.support_]
        boruta_feature_idx = [protein_list.index(f) for f in boruta_features]
        boruta_selection_counts[boruta_feature_idx] += 1
        if len(boruta_features) == 0:
            print("No features selected by Boruta. Skipping Random Forest training.")
            continue
        print(f"Evaluating RF on chosen params and boruta features")
        rf_eval = RandomForestClassifier(**best_rf_params,
                                         random_state=SEED, n_jobs=-1)
        rf_eval.fit(outer_X_train[:, boruta_feature_idx], outer_y_train)
        rf_test_auc = roc_auc_score(outer_y_test, rf_eval.predict_proba(outer_X_test[:, boruta_feature_idx])[:, 1])
        rf_test_ap = average_precision_score(outer_y_test, rf_eval.predict_proba(outer_X_test[:, boruta_feature_idx])[:, 1])
        print(f"Random Forest with Boruta feature selection test AUC: {rf_test_auc:.4f} | test AP: {rf_test_ap:.4f}")
        # extracting feature importances from the trained Random Forest model
        feature_importances = rf_eval.feature_importances_
        # create a dataframe with feature names and their importances
        feature_importance_df = pd.DataFrame({
            'protein': boruta_features,
            'importance': feature_importances
        }).sort_values(by='importance', ascending=False).reset_index(drop=True)

        outer_results.append({
            'dataset': dataset,
            'disease': disease,
            'outer_fold': fold_idx,
            'method': 'RF-Boruta',
            'num_features': len(boruta_features),
            'test_auc': rf_test_auc,
            'test_ap': rf_test_ap
        })

    outer_results_df = pd.DataFrame(outer_results)

    if not outer_results_df.empty:
        auc_summary = outer_results_df.groupby('method')['test_auc'].agg(['mean', 'std'])
        ap_summary = outer_results_df.groupby('method')['test_ap'].agg(['mean', 'std'])
        print(f"\nSummary of test AUC for {dataset} - {disease}:\n{auc_summary}\n")
        print(f"\nSummary of test AP for {dataset} - {disease}:\n{ap_summary}\n")


    # l1 freqency
    l1_frequency_df = pd.DataFrame({
        'protein': protein_list,
        'l1_selection_count': l1_selection_counts,
        'l1_selection_frequency': l1_selection_counts / outer_cv.get_n_splits()
    })

    # l1 coefficients of selected features
    l1_coefficients_df = pd.DataFrame({
        'protein': l1_features,
        'l1_coefficient': l1_coefficients
    })

    boruta_frequency_df = pd.DataFrame({
        'protein': protein_list,
        'boruta_selection_count': boruta_selection_counts,
        'boruta_selection_frequency': boruta_selection_counts / outer_cv.get_n_splits()
    })

    gini_importance_df = feature_importance_df
    # save results to csv
    results_dir = PROJECT_ROOT / "outputs" / "supervised_models" / f"{dataset}_{disease}"
    results_dir.mkdir(parents=True, exist_ok=True)
    l1_frequency_df.to_csv(results_dir / "l1_frequency.csv", index=False)
    boruta_frequency_df.to_csv(results_dir / "boruta_frequency.csv", index=False)
    gini_importance_df.to_csv(results_dir / "gini_importance.csv", index=False)
    l1_coefficients_df.to_csv(results_dir / "l1_coefficients.csv", index=False)

    return l1_frequency_df, boruta_frequency_df, gini_importance_df, outer_results_df

def cross_reference_limma(
    l1_frequency_df: pd.DataFrame,
    boruta_frequency_df: pd.DataFrame,
    limma_df: pd.DataFrame,
    threshold: float = 0.01, # same as in notebooks 
    selection_frequency: float = 0.6
):
    """
    Checks overlap between features selected by L1-regularized logistic regression, Boruta feature selection, and those identified as significant by limma differential expression analysis.
    
    selection_frequency: float, default=0.6
        The minimum selection frequency for a feature to be considered selected by L1 or Boruta i.e. 0.6 = 60% of outer folds. Features selected in fewer folds will be ignored.
    """

    limma_significant = limma_df[(limma_df['adj.P.Val'] < threshold) & (abs(limma_df['logFC']) > 0.5)]['protein'].tolist()

    l1_selected = l1_frequency_df[l1_frequency_df['l1_selection_frequency'] >= selection_frequency]['protein'].tolist()
    boruta_selected = boruta_frequency_df[boruta_frequency_df['boruta_selection_frequency'] >= selection_frequency]['protein'].tolist()

    summary_rows = []
    for method, selected_set in [('L1', l1_selected), ('Boruta', boruta_selected)]:
        overlap = set(selected_set).intersection(set(limma_significant))

        concordance = len(overlap) / len(limma_significant) if limma_significant else np.nan

        print(f"{method} selected {len(selected_set)} features, {len(overlap)} overlap with limma significant features, concordance: {concordance:.2%}")
        summary_rows.append({
            'method': method,
            'num_selected': len(selected_set),
            'num_limma_significant': len(limma_significant),
            'num_overlap_with_limma': len(overlap),
            'concordance_with_limma': concordance
        })

    summary_df = pd.DataFrame(summary_rows)
    return summary_df

def plot_venn_diagram(l1_selected, boruta_selected, limma_significant, dataset, disease, save_dir):
    """
    Plots a Venn diagram showing the overlap between features selected by L1-regularized logistic regression, Boruta feature selection, and those identified as significant by limma differential expression analysis.
    """
    from matplotlib_venn import venn3

    plt.figure(figsize=(8, 8))
    # ensure circles are same size
    venn3([set(l1_selected), set(boruta_selected), set(limma_significant)],
          set_labels=('L1', 'Boruta', 'Limma'),
          set_colors=('skyblue', 'lightgreen', 'lightcoral'))
    
    plt.title(f"Feature Selection Overlap for {dataset} - {disease}")
    plt.savefig(save_dir / "feature_selection_venn.png")
    plt.close()


if __name__ == "__main__":

    for dataset in ['ibdome']:
        for disease in ['CD', 'UC']:
            print(f"{dataset} - {disease}")

            # load pandas dataframe with features only
            subset = extract_subset(dataset=dataset, disease=disease, format='pandas', features_only=True)
            protein_list = subset.columns.tolist() # extract protein names from dataframe columns
            features = subset.values # convert dataframe to numpy array for sklearn

            # get consensus labels from unsupervised clustering results
            results_dir = PROJECT_ROOT / "outputs" / "model_results" / f"{dataset}_{disease}"
            # take lastest dir according to alphanumeric order
            latest_dir = sorted(results_dir.iterdir())[-1]
            print(f"Loading model labels from: {latest_dir}")
            label_dir = latest_dir / "model_labels.csv"
            labels = pd.read_csv(label_dir)
            consensus_labels = labels['consensus_labels'].values

            # map 1 and 2 to 0 and 1 for binary classification
            consensus_labels = np.where(consensus_labels == 1, 0, 1)

            # print consensus label value counts
            unique, counts = np.unique(consensus_labels, return_counts=True)
            print(f"Consensus label value counts: {dict(zip(unique, counts))}")

            feature_names_array = np.array(protein_list)
            l1_selection_counts = np.zeros(len(protein_list))
            boruta_selection_counts = np.zeros(len(protein_list))

            # separate into training and test for nested cross-validation + external validation
            # train set used for nested cross-validation to tune hyperparameters and extract minimal feature panels
            # test set used as final evaluation after nested cv
            X_train, X_test, y_train, y_test = train_test_split(features, consensus_labels, test_size=0.2, stratify=consensus_labels, random_state=SEED)

            nested_cv_results = nested_cv(X_train, y_train, protein_list, dataset, disease)
            l1_frequency_df, boruta_frequency_df, gini_importance_df, outer_results_df = nested_cv_results

            # refit models on entire training set and evaluate on held-out test set
            print(f"Refitting models on entire training set and evaluating on held-out test set...")
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED) # ensure both L1 LR and Boruta RF use the same CV splits for fair comparison
            # test on the held-out test set
            print(f"Evaluating on held-out test set...")
            # L1-regularized logistic regression
            l1_features, l1_C = _extract_l1_panel(X_train, y_train, protein_list, cv)
            l1_feature_idx = [protein_list.index(f) for f in l1_features]
            clf = LogisticRegression(l1_ratio=1.0,  # for pure L1 regularization
                                     solver='liblinear',
                                     C=l1_C,
                                     random_state=SEED,
                                     max_iter=1000)
            l1_train = X_train[:, l1_feature_idx]
            l1_test = X_test[:, l1_feature_idx]
            clf.fit(l1_train, y_train)
            l1_test_auc = roc_auc_score(y_test, clf.predict_proba(l1_test)[:, 1])
            l1_test_ap = average_precision_score(y_test, clf.predict_proba(l1_test)[:, 1])
            print(f"L1-regularized logistic regression test AUC on held-out test set: {l1_test_auc:.4f} | test AP: {l1_test_ap:.4f}")

            # finalize l1 coefficients of selected features
            l1_coefficients = clf.coef_[0]
            l1_features_df = pd.DataFrame({
                'protein': l1_features,
                'l1_coefficient': l1_coefficients
            })
            supervised_dir = PROJECT_ROOT / "outputs" / "supervised_models" / f"{dataset}_{disease}"
            l1_features_df.to_csv(supervised_dir / "test_l1_features.csv", index=False)

            # shap analysis
            lr_explainer = shap.LinearExplainer(clf, l1_train, seed=SEED)
            lr_shap_values_train = lr_explainer.shap_values(l1_train)
            lr_shap_values_test = lr_explainer.shap_values(l1_test)
            shap.summary_plot(lr_shap_values_test, l1_test, feature_names=l1_features, show=False)
            plt.title(f"L1-regularized Logistic Regression SHAP Summary for {dataset} - {disease}", fontweight='bold')
            plt.tight_layout()
            plt.savefig(supervised_dir / "test_l1_shap_summary.png")
            plt.close()

            # mean abs SHAP per protein 
            # compariable "importance" number alongside L1 coefficients
            mean_abs_shap = np.mean(np.abs(lr_shap_values_train), axis=0)
            importance_df = pd.DataFrame({
                'protein': l1_features,
                'mean_abs_shap': mean_abs_shap,
                'l1_coefficient': l1_coefficients
            }).sort_values(by='mean_abs_shap', ascending=False).reset_index(drop=True)
            importance_df.to_csv(supervised_dir / "test_l1_shap_importance.csv", index=False)

            # Random Forest with Boruta feature selection
            best_rf_params = _tune_rf(X_train, y_train, cv)
            rf = RandomForestClassifier(**best_rf_params,
                                        random_state=SEED, n_jobs=-1)
            boruta_selector = BorutaPy(rf, 
                                       n_estimators='auto', 
                                       random_state=SEED,
                                       max_iter=100)
            boruta_selector.fit(X_train, y_train)
            rf_features = np.array(protein_list)[boruta_selector.support_]
            rf_feature_idx = [protein_list.index(f) for f in rf_features]
            if len(rf_features) == 0:
                print("No features selected by Boruta. Skipping Random Forest training on held-out test set.")
            else:
                rf_eval = RandomForestClassifier(**best_rf_params,
                                                 random_state=SEED, n_jobs=-1)
                rf_train = X_train[:, rf_feature_idx]
                rf_test = X_test[:, rf_feature_idx]
                rf_eval.fit(rf_train, y_train)
                rf_test_auc = roc_auc_score(y_test, rf_eval.predict_proba(rf_test)[:, 1])
                rf_test_ap = average_precision_score(y_test, rf_eval.predict_proba(rf_test)[:, 1])
                print(f"Random Forest with Boruta feature selection test AUC on held-out test set: {rf_test_auc:.4f} | test AP: {rf_test_ap:.4f}")
                # final boruta features + gini importance
                feature_importances = rf_eval.feature_importances_
                rf_features_df = pd.DataFrame({
                    'protein': rf_features,
                    'gini_importance': feature_importances
                }).sort_values(by='gini_importance', ascending=False).reset_index(drop=True)
                rf_features_df.to_csv(supervised_dir / "test_rf_features.csv", index=False)

                # shap analysis
                rf_explainer = shap.TreeExplainer(rf_eval, feature_names=rf_features)
                rf_shap_values_train = rf_explainer.shap_values(rf_train)
                rf_shap_values_test = rf_explainer.shap_values(rf_test)

                sv_train_plot = rf_shap_values_train[..., 1] if rf_shap_values_train.ndim == 3 else rf_shap_values_train
                sv_test_plot = rf_shap_values_test[..., 1] if rf_shap_values_test.ndim == 3 else rf_shap_values_test

                shap.summary_plot(sv_test_plot, rf_test, feature_names=rf_features, show=False)
                plt.title(f"Random Forest with Boruta feature selection SHAP Summary for {dataset} - {disease}", fontweight='bold')
                plt.tight_layout()
                plt.savefig(supervised_dir / "test_rf_shap_summary.png")
                plt.close()

                # mean abs SHAP per protein
                mean_abs_shap_rf = np.mean(np.abs(sv_train_plot), axis=0)
                importance_rf_df = pd.DataFrame({
                    'protein': rf_features,
                    'mean_abs_shap': mean_abs_shap_rf,
                    'gini_importance': feature_importances
                }).sort_values(by='mean_abs_shap', ascending=False).reset_index(drop=True)
                importance_rf_df.to_csv(supervised_dir / "test_rf_shap_importance.csv", index=False)

            with open(supervised_dir / "INFO.txt", 'w') as f:
                f.write(f"{dataset} - {disease}\n")
                f.write(f"Nested CV summary:")
                summary = outer_results_df.groupby('method')['test_auc'].agg(['mean', 'std'])
                f.write(f"{summary}\n")
                f.write(f"L1-regularised Logistic Regression:")
                l1_summary = f"Selected features: {l1_features}\nBest C: {l1_C}\nTest AUC on held-out test set: {l1_test_auc:.4f}\nTest AP on held-out test set: {l1_test_ap:.4f}\n"
                f.write(l1_summary)
                f.write(f"Random Forest with Boruta feature selection:")
                rf_summary = f"Selected features: {rf_features}\nBest RF params: {best_rf_params}\nTest AUC on held-out test set: {rf_test_auc:.4f}\nTest AP on held-out test set: {rf_test_ap:.4f}\n"
                f.write(rf_summary)
                f.write("See cross_reference_summary.csv for overlap with limma results\n")
                f.write("="*50 + "\n")

            # cross-reference with limma results
            limma_dir = PROJECT_ROOT / "outputs" / "r_results" 
            limma_file = limma_dir / f"{dataset}_{disease}_limma.csv"

            if limma_file.exists():
                limma_df = pd.read_csv(limma_file)
                summary_df = cross_reference_limma(l1_frequency_df, boruta_frequency_df, limma_df,
                                                   threshold=0.01, selection_frequency=0.6)
                summary_df.to_csv(supervised_dir / "cross_reference_summary.csv", index=False)
                # plot venn diagram
                limma_significant = limma_df[(limma_df['adj.P.Val'] < 0.01) & (abs(limma_df['logFC']) > 0.5)]['protein'].tolist()
                l1_selected = l1_frequency_df[l1_frequency_df['l1_selection_frequency'] >= 0.6]['protein'].tolist()
                boruta_selected = boruta_frequency_df[boruta_frequency_df['boruta_selection_frequency'] >= 0.6]['protein'].tolist()
                plot_venn_diagram(l1_selected, boruta_selected, limma_significant, dataset, disease, supervised_dir)
            else:
                print(f"Limma results file not found for {dataset} - {disease}. Skipping cross-reference.")
            print(f"Completed training supervised classifiers for {dataset} - {disease}\n")
    print(f"Completed training supervised classifiers for all diseases")