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
        data_dir = PROJECT_ROOT / "data" / "ibdome" / "preprocessed" / f"{disease.lower()}"

    elif dataset == 'ukb':
        data_dir = PROJECT_ROOT / "data" / "ukb" / "preprocessed" / f"{disease.lower()}"

    else:
        raise ValueError("Invalid dataset. Choices: 'ibdome', 'ukb'.")

    print(f"Loading ComBat-corrected and Uncorrected data for {dataset} | {disease}")

    if dataset == 'ibdome':
        combat_df = pd.read_csv(data_dir / "combat_corrected.csv")
    elif dataset == 'ukb':
        combat_df = pd.read_csv(data_dir / "pre_combat.csv")  # For UKB, we don't have ComBat-corrected data, so we use uncorrected data as a placeholder

    if dataset == 'ibdome' or dataset == 'ukb':
        uncorrected_df = pd.read_csv(data_dir / "pre_combat.csv")
    elif dataset == 'joint':
        uncorrected_df = pd.read_csv(data_dir / "proteomics.csv")  # For joint dataset, we use ComBat-corrected data as a placeholder for uncorrected data

    # check columns are the same
    if not combat_df.columns.equals(uncorrected_df.columns):
        raise ValueError("Columns of ComBat-corrected and Uncorrected dataframes do not match.")

    metadata_df = load_processed_metadata(dataset, disease)

    disease_col = 'disease' if dataset == 'ibdome' else 'diagnosis'

    disease_metadata = metadata_df[metadata_df[disease_col] == disease].copy()

    id_col = 'subject_id' if dataset == 'ibdome' else 'id'

    uncorrected_df = uncorrected_df[uncorrected_df[id_col].isin(disease_metadata[id_col])].copy()

    if dataset == 'ibdome':
        combat_df = combat_df[combat_df[id_col].isin(disease_metadata[id_col])].copy()
    else:
        combat_df = uncorrected_df.copy()  # For UKB, we don't have ComBat-corrected data, so we use uncorrected data as a placeholder

    check_alignment(combat_df, uncorrected_df, disease_metadata)

    if dataset == 'ibdome':
        batch_mapping = {'ibdome_berlin': 0, 'ibdome_erlangen': 1}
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

def load_raw_metadata(dataset: str) -> pd.DataFrame:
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
        metadata_path = PROJECT_ROOT / "data" / "ukb" / "raw" / "raw_metadata.csv"

    print(f"Loading metadata CSV from: {metadata_path}")
    metadata = pd.read_csv(metadata_path)

    print(f"Metadata shape: {metadata.shape}, Columns: {metadata.columns.tolist()}")

    return metadata

def load_processed_metadata(dataset: str, disease: str) -> pd.DataFrame:
    """
    Load processed metadata for the specified dataset.

    Parameters
    ----------
    dataset (str): The source of the data ('ibdome' or 'ukbb').

    Returns
    -------
    pd.DataFrame: The loaded processed metadata.
    """
    print(f"Loading processed metadata for dataset: {dataset}")
    dataset = dataset.lower()
    disease = disease.lower()
    if dataset not in ['ibdome', 'ukb']:
        raise ValueError("Invalid dataset. Choices: 'ibdome' or 'ukb'.")

    if dataset == 'ibdome':
        print(f"Loading processed metadata for {dataset}")
        metadata_path = PROJECT_ROOT / "data" / "ibdome" / "preprocessed" / disease / "metadata.csv"

    if dataset == 'ukb':
        print(f"Loading processed metadata for {dataset}")
        metadata_path = PROJECT_ROOT / "data" / "ukb" / "preprocessed" / disease / "metadata.csv"

    print(f"Loading processed metadata CSV from: {metadata_path}")
    metadata = pd.read_csv(metadata_path)

    print(f"Processed Metadata shape: {metadata.shape}, Columns: {metadata.columns.tolist()}")

    return metadata

def load_raw_proteomics(dataset: str) -> pd.DataFrame:
    raw_dir = PROJECT_ROOT / "data" / dataset / "raw" 

    if dataset == 'ibdome':
        proteomics_path = raw_dir / "raw_fts_proteomics.csv"
    elif dataset == 'ukb':
        proteomics_path = raw_dir / "raw_proteomics.csv"

    raw_df = pd.read_csv(proteomics_path)

    return raw_df