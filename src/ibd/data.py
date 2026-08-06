"""
Functions for loading and extracting data from the IBDome and UK Biobank datasets.
"""

import pandas as pd
import numpy as np


from ibd.config import set_seed, PROJECT_ROOT
set_seed()
    
def load_data(source: str, dataset: str, raw: bool) -> pd.DataFrame:
    """
    Load data from the specified source and dataset.

    Parameters
    ----------
    source (str): The source of the data ('ibdome' or 'ukbb').
    dataset (str): The specific dataset to load.

    Returns
    -------
    pd.DataFrame: The loaded dataset.
    """

    if source not in ['ibdome', 'ukbb']:
        raise ValueError("Invalid source. Choose 'ibdome' or 'ukbb'.")

    if dataset not in ['proteomics', 'metadata']:
        raise ValueError("Invalid dataset. Choose 'proteomics' or 'metadata'.")

    if dataset == 'metadata':
        raw = True
    
    string = "raw" if raw else "preprocessed"
    print(f"Loading -- {dataset} -- {source} -- {string}")

    dir = None
    if source == 'ibdome':
        if raw:
            dir = PROJECT_ROOT / "data" / "ibdome" / "raw"
            if dataset == 'proteomics':
                path = str(dir) + "/raw_fts_proteomics.csv"
            
            elif dataset == 'metadata':
                path = str(dir) + "/subject_level_metadata.csv"
        else:
            dir = PROJECT_ROOT / "data" / "ibdome" / "preprocessed" 
            if dataset == 'proteomics':
                path = str(dir) + "/z_score_normalised.csv"

    elif source == "ukbb":
        if raw:
            dir = PROJECT_ROOT / "data" / "ukbb" / "raw"
            if dataset == 'proteomics':
                path = str(dir) + '/raw_proteomics.csv'
            elif dataset == 'metadata':
                path = str(dir) + '/raw_metadata.csv'
        else:
            dir = PROJECT_ROOT / "data" / "ukbb" / "preprocessed"
            if dataset == 'proteomics':
                path = str(dir) + '/z_score_normalised.csv'

    print(f"Loading CSV from: {path}")

    data = pd.read_csv(path)

    return data

def extract_subset(dataset: str, disease: str, format: str, features_only: bool) -> np.ndarray | pd.DataFrame:
    """
    Extract a subset of the proteomics data based on the specified disease.

    Parameters
    ----------
    dataset (str): The source of the data ('ibdome' or 'ukbb').
    disease (str): The disease to filter by ('CD' or 'UC').
    format (str): The format of the returned data ('np' for numpy array, 'pandas' for pandas DataFrame).
    features_only (bool): Whether to return only the feature columns (True) or include metadata columns (False).

    Returns
    -------
    np.ndarray or pd.DataFrame: The extracted subset of the data.
    """
    print(f"Extracting subset for disease: {disease} from dataset: {dataset}")
    dataset = dataset.lower()
    if dataset not in ['ukbb', 'ibdome']:
        raise ValueError("Invalid dataset. Choose 'ukbb' or 'ibdome'.")

    disease = disease.upper()
    if disease not in ['CD', 'UC']:
        raise ValueError("Invalid disease. Choose 'CD' or 'UC'.")
    
    if format not in ['np', 'pandas']:
        raise ValueError("Invalid requested format. Choose 'pandas' or 'np'.")
    
    proteomics = load_data(source = dataset, dataset = 'proteomics', raw = False)
    metadata = load_data(source = dataset, dataset = 'metadata', raw = False)

    id_col = 'id' if dataset == 'ukbb' else 'subject_id'
    disease_col = 'diagnosis' if dataset == 'ukbb' else 'disease'

    merged = proteomics.merge(metadata[[id_col, disease_col]], on=id_col, how="inner")

    subset = merged[merged[disease_col] == disease].copy()

    if features_only:
        subset = subset.drop(columns=[id_col, disease_col]) # drop non-feature columns
    print(f"Features extracted {dataset} | {disease}\n")
    return subset.values if format == 'np' else subset