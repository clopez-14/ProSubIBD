"""
Functions for loading and extracting data from the IBDome and UK Biobank datasets.
"""

import pandas as pd
import numpy as np


from ibd.config import set_seed, PROJECT_ROOT
set_seed()

def check_alignment(corrected_df, uncorrected_df, metadata_df):
    """
    Check if the data and metadata are aligned based on subject_id.

    Parameters
    ----------
        corrected_df (pd.DataFrame):
            DataFrame containing the batch-corrected data with subject_id as one of the columns.
        uncorrected_df (pd.DataFrame):
            DataFrame containing the uncorrected data with subject_id as one of the columns.
        metadata_df (pd.DataFrame):
            DataFrame containing the metadata with subject_id as one of the columns. 
    
    Returns
    -------
        bool:
            True if the data and metadata are aligned, False otherwise.
    """
    # check if subject_id column exists in all dataframes
    id_col = 'subject_id'
    if id_col not in corrected_df.columns:
        id_col = 'id'

    # check if number of samples match
    if corrected_df.shape[0] != uncorrected_df.shape[0]:
        raise ValueError(f"Number of samples in corrected data ({corrected_df.shape[0]}) does not match uncorrected data ({uncorrected_df.shape[0]}).")

    if corrected_df.shape[0] != metadata_df.shape[0]:
        raise ValueError(f"Number of samples in corrected data ({corrected_df.shape[0]}) does not match metadata ({metadata_df.shape[0]}).")

    if not (corrected_df[id_col].values == uncorrected_df[id_col].values).all():
        raise ValueError("Subject IDs in corrected data do not match those in uncorrected data.")

    if not (corrected_df[id_col].values == metadata_df[id_col].values).all():
        raise ValueError("Subject IDs in corrected data do not match those in metadata.")

    if not (uncorrected_df[id_col].values == metadata_df[id_col].values).all():
        raise ValueError("Subject IDs in uncorrected data do not match those in metadata.")

    # check features of corrected and uncorrected data match
    corrected_features = corrected_df.drop(columns=[id_col]).columns
    uncorrected_features = uncorrected_df.drop(columns=[id_col]).columns
    if not (corrected_features == uncorrected_features).all():
        raise ValueError("Features in corrected data do not match those in uncorrected data.")

    return True

def prepare_data(dataset: str, disease: str):
    """
    Prepare the data for the specified dataset and disease.

    Parameters
    ----------
    dataset (str): The source of the data ('ibdome' or 'ukb').
    disease (str): The disease to filter by ('CD' or 'UC').

    Returns
    -------
    tuple: A tuple containing the ComBat-corrected features, Uncorrected features, list of protein names, batch labels
    """
    if dataset == 'ibdome':
        data_dir = PROJECT_ROOT / "data" / "ibdome" / "preprocessed_v2" / f"{disease.upper()}"

    elif dataset == 'ukb':
        data_dir = PROJECT_ROOT / "data" / "ukb" / "preprocessed_v2" / f"{disease.upper()}"

    elif dataset == 'joint':
        data_dir = PROJECT_ROOT / "data" / "ibdome_ukb" / f"{disease.upper()}" / "processed"

    else:
        raise ValueError("Invalid dataset. Choices: 'ibdome', 'ukb', or 'joint'.")

    print(f"Loading ComBat-corrected and Uncorrected data for {dataset} | {disease}")

    if dataset == 'ibdome':
        combat_df = pd.read_csv(data_dir / "combat_corrected.csv")
    elif dataset == 'ukb':
        combat_df = pd.read_csv(data_dir / "pre_combat.csv")  # For UKB, we don't have ComBat-corrected data, so we use uncorrected data as a placeholder
    elif dataset == 'joint':
        combat_df = pd.read_csv(data_dir / "proteomics.csv")  # For joint dataset, we use ComBat-corrected data


    if dataset == 'ibdome' or dataset == 'ukb':
        uncorrected_df = pd.read_csv(data_dir / "pre_combat.csv")
    elif dataset == 'joint':
        uncorrected_df = pd.read_csv(data_dir / "proteomics.csv")  # For joint dataset, we use ComBat-corrected data as a placeholder for uncorrected data

    # check columns are the same
    if not combat_df.columns.equals(uncorrected_df.columns):
        raise ValueError("Columns of ComBat-corrected and Uncorrected dataframes do not match.")

    if dataset == 'joint':
        metadata_df = pd.read_csv(data_dir / "metadata.csv")
    else:
        metadata_df = load_metadata(dataset)

    disease_col = 'disease' if dataset == 'ibdome' or dataset == 'joint' else 'diagnosis'

    disease_metadata = metadata_df[metadata_df[disease_col] == disease].copy()

    id_col = 'subject_id' if dataset == 'ibdome' or dataset == 'joint' else 'id'

    uncorrected_df = uncorrected_df[uncorrected_df[id_col].isin(disease_metadata[id_col])].copy()

    if dataset == 'ibdome':
        combat_df = combat_df[combat_df[id_col].isin(disease_metadata[id_col])].copy()
    else:
        combat_df = uncorrected_df.copy()  # For UKB, we don't have ComBat-corrected data, so we use uncorrected data as a placeholder

    check_alignment(combat_df, uncorrected_df, disease_metadata)

    if dataset == 'ibdome':
        batch_mapping = {'ibdome_berlin': 0, 'ibdome_erlangen': 1}
        batch_labels = disease_metadata['dataset'].map(batch_mapping).values

    elif dataset == 'joint':
        batch_mapping = {'ibdome_berlin': 0, 'ibdome_erlangen': 1, 'ukb': 2}
        batch_labels = disease_metadata['dataset'].map(batch_mapping).values

    else:
        # placeholder
        batch_labels = np.zeros(len(disease_metadata), dtype=int)

    ids = disease_metadata[id_col].values
    proteins = combat_df.columns.tolist()[1:]  # exclude subject_id

    combat_features = combat_df.drop(columns=[id_col]).values
    uncorrected_features = uncorrected_df.drop(columns=[id_col]).values

    print(f"Data extraction complete for {dataset} | {disease}")
    return ids, combat_features, uncorrected_features, proteins, batch_labels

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

    if source not in ['ibdome', 'ukb']:
        raise ValueError("Invalid source. Choices: 'ibdome' or 'ukb'.")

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

    if source == 'ukb':
        if raw:
            dir = PROJECT_ROOT / "data" / "ukb" / "raw"
            if dataset == 'proteomics':
                path = str(dir) + "/raw_proteomics.csv"
            
            elif dataset == 'metadata':
                path = str(dir) + "/raw_metadata.csv"
        else:
            dir = PROJECT_ROOT / "data" / "ukb" / "preprocessed" 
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
    if dataset not in ['ibdome', 'ukb']:
        raise ValueError("Invalid dataset. Choices: 'ibdome' or 'ukb'.")

    if dataset == 'ibdome':
        print(f"Loading subject-level metadata for {dataset}")
        metadata_path = PROJECT_ROOT / "data" / "ibdome" / "raw" / "subject_level_metadata.csv"

    if dataset == 'ukb':
        print(f"Loading metadata for {dataset}")
        metadata_path = PROJECT_ROOT / "data" / "ukb" / "preprocessed" / "metadata_filtered.csv"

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