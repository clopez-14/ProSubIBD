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

    if source not in ['ibdome']:
        raise ValueError("Invalid source. Choices: 'ibdome'.")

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
                path = str(dir) + "/inverse_normal_transformed.csv"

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
    if dataset not in ['ibdome']:
        raise ValueError("Invalid dataset. Choices: 'ibdome'.")

    disease = disease.upper()
    if disease not in ['CD', 'UC']:
        raise ValueError("Invalid disease. Choose 'CD' or 'UC'.")
    
    if format not in ['np', 'pandas']:
        raise ValueError("Invalid requested format. Choose 'pandas' or 'np'.")
    
    proteomics = load_data(source = dataset, dataset = 'proteomics', raw = False)
    metadata = load_data(source = dataset, dataset = 'metadata', raw = False)

    id_col = 'subject_id'
    disease_col = 'disease'
    batch_col = 'dataset'

    merged = proteomics.merge(metadata[[id_col, disease_col, batch_col]], on=id_col, how="inner")

    subset = merged[merged[disease_col] == disease].copy()

    if features_only:
        subset = subset.drop(columns=[id_col, disease_col, batch_col]) # drop non-feature columns
    print(f"Features extracted {dataset} | {disease}\n")
    return subset.values if format == 'np' else subset

def load_metadata(dataset: str) -> pd.DataFrame:
    """
    Load metadata for the specified dataset.

    Parameters
    ----------
    dataset (str): The source of the data ('ibdome' or 'ukbb').

    Returns
    -------
    pd.DataFrame: The loaded metadata.
    """
    print(f"Loading metadata for dataset: {dataset}")
    dataset = dataset.lower()
    if dataset not in ['ibdome']:
        raise ValueError("Invalid dataset. Choices: 'ibdome'.")

    if dataset == 'ibdome':
        print(f"Loading subject-level metadata for {dataset}")
        metadata_path = PROJECT_ROOT / "data" / "ibdome" / "raw" / "subject_level_metadata.csv"

    print(f"Loading metadata CSV from: {metadata_path}")
    metadata = pd.read_csv(metadata_path)

    print(f"Metadata shape: {metadata.shape}, Columns: {metadata.columns.tolist()}")

    return metadata

def load_proteomics(dataset: str, version: str = "raw", disease: str = None) -> tuple[np.ndarray, list[str], np.ndarray, np.ndarray | None]:
    """
    Load proteomics data for the specified dataset.

    Parameters
    ----------
    dataset (str): The source of the data ('ibdome' or 'ukbb').
    version (str): The version of the data to load ('raw' or 'preprocessed').
    disease (str): The disease to filter for ('CD' or 'UC', optional).

    Returns
    -------
    pd.DataFrame: The loaded proteomics data.
    """
    print(f"Loading proteomics data -- {dataset} | {version} | {disease if disease else 'all diseases'}")
    dataset = dataset.lower()
    if dataset not in ['ibdome']:
        raise ValueError("Invalid dataset. Choices: 'ibdome'.")

    if version not in ['raw', 'non_standardized', 'inverse_normal_transformed', 'combat_corrected']:
        raise ValueError("Invalid version. Choose: 'raw', 'non_standardized', 'inverse_normal_transformed', or 'combat_corrected'.")

    if disease not in [None, 'CD', 'UC']:
        raise ValueError("Invalid disease. Choose: 'CD', 'UC', or None (for both).")

    if dataset == 'ibdome':
        ibdome_path = PROJECT_ROOT / "data" / "ibdome"
        if version == "raw":
            proteomics_path = ibdome_path / "raw" / "raw_fts_proteomics.csv"
        elif version == "non_standardized":
            proteomics_path = ibdome_path / "preprocessed" / "non_standardized.csv"
        elif version == "inverse_normal_transformed":
            proteomics_path = ibdome_path / "preprocessed" / "inverse_normal_transformed.csv"
        elif version == "combat_corrected":
            proteomics_path = ibdome_path / "preprocessed" / "combat_corrected.csv"

        proteomics = pd.read_csv(proteomics_path)

        proteins = proteomics.columns.tolist()[1:]  # exclude subject_id

        metadata = load_metadata(dataset)
        # merge with metadata to filter by disease, and batch labels from metadata
        proteomics = proteomics.merge(metadata[['subject_id', 'disease', 'dataset']], on='subject_id', how='inner')

        

        ibdome_batch_mapping = {
            'ibdome_berlin': 0,
            'ibdome_erlangen': 1
        }

        print(f"Batch labels mapping: {ibdome_batch_mapping}")

        if disease is not None:
            proteomics = proteomics[proteomics['disease'] == disease].copy()

        print(f"Batch counts:\n{proteomics['dataset'].value_counts()}")

        batch_labels = proteomics['dataset'].map(ibdome_batch_mapping).values

        disease_labels = proteomics['disease'].map({'CD': 0, 'UC': 1}).values if disease is not None else None

        proteomics = proteomics.drop(columns=['subject_id', 'disease', 'dataset'])

        proteins = proteomics.columns.tolist()  # update proteins list after dropping columns

        proteomics = proteomics.values  # convert to numpy array

        # if not the same number of samples in proteomics, batch_labels, and disease_labels, raise an error
        if not (len(proteomics) == len(batch_labels) and (disease_labels is None or len(proteomics) == len(disease_labels))):
            raise ValueError("Mismatch in number of samples between proteomics, batch_labels, and disease_labels.")
        
        return proteomics, proteins, batch_labels, disease_labels if disease is not None else None