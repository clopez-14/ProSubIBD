"""
Combining UKB CD and IBDome CD data for discovery (same with UC)
    - CD and UC cohorts are processed separately -> proteins are merged after preprocessing so
    that the same protein panel is used for both cohorts
"""

from ibd.config import PROJECT_ROOT
from ibd.data import load_data
from ibd.preprocessing import (impute_process, variance_filtering)

from inmoose.pycombat import pycombat_norm

import pandas as pd

import re

import os

def sort_key(name):
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', name)]

def main():
    # merge metadata
    ibdome_metadata = load_data(source="ibdome", dataset="metadata", raw=True)

    # ibdome age = sample year from 'date' (Y-m-d) - birth year (Y)
    ibdome_metadata['sample_year'] = pd.to_datetime(ibdome_metadata["date"]).dt.year
    ibdome_metadata['birth_year'] = pd.to_numeric(ibdome_metadata["birth_year"], errors='coerce')
    ibdome_metadata['age'] = ibdome_metadata["sample_year"] - ibdome_metadata["birth_year"]

    # UKB
    ukb_metadata = load_data(source="ukb", dataset="metadata", raw=True)

    # rename ukb id and disease column to match ibdome
    ukb_metadata = ukb_metadata.rename(columns={"id": "subject_id", "diagnosis": "disease"})
    # convert ukb id to string to match ibdome
    ukb_metadata["subject_id"] = ukb_metadata["subject_id"].astype(str)
    # ukb 0: female, 1: male
    ukb_metadata["sex"] = ukb_metadata['sex'].map({0: "female", 1: "male"}) # match ibdome sex column

    # common vars
    common_vars = ["age", "sex"]

    ukb_metadata["dataset"] = "ukb"

    ibdome_sub = ibdome_metadata[["subject_id", "disease", "dataset", "age", "sex"]].copy()
    ukb_sub = ukb_metadata[["subject_id", "disease", "dataset", "age", "sex"]].copy()

    # concatenate metadata
    merged_metadata = pd.concat([ibdome_sub, ukb_sub], ignore_index=True)

    # make sure age is int
    merged_metadata['age'] = pd.to_numeric(merged_metadata['age'], errors='coerce')

    cd_metadata = merged_metadata[merged_metadata["disease"] == "CD"].copy()
    cd_dataset_counts = cd_metadata["dataset"].value_counts()
    print(f"Total CD samples: {len(cd_metadata)}")
    print(f"CD samples by dataset:\n{cd_dataset_counts.to_string()}")


    uc_metadata = merged_metadata[merged_metadata["disease"] == "UC"].copy()
    uc_dataset_counts = uc_metadata["dataset"].value_counts()
    print(f"Total UC samples: {len(uc_metadata)}")
    print(f"UC samples by dataset:\n{uc_dataset_counts.to_string()}")

    DATA_DIR = PROJECT_ROOT / "data" / "ibdome_ukb" 
    raw_cd_dir = DATA_DIR / "CD" / "raw"
    raw_uc_dir = DATA_DIR / "UC" / "raw"

    os.makedirs(raw_cd_dir, exist_ok=True)
    os.makedirs(raw_uc_dir, exist_ok=True)

    cd_metadata.to_csv(raw_cd_dir / "metadata.csv", index=False)
    uc_metadata.to_csv(raw_uc_dir / "metadata.csv", index=False)

    print(f"Saved CD and UC metadata to {DATA_DIR}")


    # load proteomics data for CD and UC
    ibdome_proteomics = load_data(source="ibdome", dataset="proteomics", raw=True)
    ukb_proteomics = load_data(source="ukb", dataset="proteomics", raw=True)
    ukb_proteomics = ukb_proteomics.rename(columns={"id": "subject_id"})
    ukb_proteomics["subject_id"] = ukb_proteomics["subject_id"].astype(str)  # ensure subject_id is string

    IBDOME92_TO_HGNC = {
        'IL8': 'CXCL8', 'MCP-1': 'CCL2', 'MCP-2': 'CCL8', 'MCP-3': 'CCL7', 'MCP-4': 'CCL13',
        '4E-BP1': 'EIF4EBP1', 'ST1A1': 'SULT1A1', 'TRANCE': 'TNFSF11', 'EN-RAGE': 'S100A12',
        'SCF': 'KITLG', 'TGF-alpha': 'TGFA', 'Flt3L': 'FLT3LG', 'OPG': 'TNFRSF11B', 'IFN-gamma': 'IFNG',
        'IL-17A': 'IL17A', 'IL-17C': 'IL17C', 'IL-12B': 'IL12B', 'IL-18R1': 'IL18R1',
        'IL-10RA': 'IL10RA', 'CASP-8': 'CASP8', 'MMP-1': 'MMP1', 'MMP-10': 'MMP10',
        'FGF-19': 'FGF19', 'FGF-21': 'FGF21', 'FGF-23': 'FGF23', 'NT-3': 'NTF3', 'LAP TGF-beta-1': 'TGFB1',
        'uPA': 'PLAU', 'TRAIL': 'TNFSF10', 'PD-L1': 'CD274', 'TWEAK': 'TNFSF12', 'TNFB': 'LTA',
        'IL-2RB': 'IL2RB', 'IL-1 alpha': 'IL1A', 'LIF-R': 'LIFR', 'IL-15RA': 'IL15RA', 'IL-10RB': 'IL10RB',
        'IL-24': 'IL24', 'CSF-1': 'CSF1', 'FGF-5': 'FGF5', 'IL-22 RA1': 'IL22RA1', 'IL-20': 'IL20',
        'IL-20RA': 'IL20RA', 'Beta-NGF': 'NGF',
    }

    # rename ibdome proteins to match hgnc symbols
    ibdome_proteomics = ibdome_proteomics.rename(columns=IBDOME92_TO_HGNC)

    # filter ukb proteomics to same 92 protein panel
    ukb_proteomics = ukb_proteomics[ibdome_proteomics.columns]

    # check to make sure all proteins are present in both datasets
    if not set(ibdome_proteomics.columns).issubset(set(ukb_proteomics.columns)):
        missing_proteins = set(ibdome_proteomics.columns) - set(ukb_proteomics.columns)
        raise ValueError(f"Proteins missing in UKB proteomics data: {missing_proteins}")


    cd_ibdome_proteomics = ibdome_proteomics[ibdome_proteomics["subject_id"].isin(cd_metadata["subject_id"])]
    uc_ibdome_proteomics = ibdome_proteomics[ibdome_proteomics["subject_id"].isin(uc_metadata["subject_id"])]

    cd_ukb_proteomics = ukb_proteomics[ukb_proteomics["subject_id"].isin(cd_metadata["subject_id"])]
    uc_ukb_proteomics = ukb_proteomics[ukb_proteomics["subject_id"].isin(uc_metadata["subject_id"])]

    # ensure the ids across disease and dataset
    cd_ids = set(cd_ibdome_proteomics["subject_id"]).union(set(cd_ukb_proteomics["subject_id"]))
    uc_ids = set(uc_ibdome_proteomics["subject_id"]).union(set(uc_ukb_proteomics["subject_id"]))

    assert cd_ids == set(cd_metadata["subject_id"]), "CD subject IDs do not match between proteomics and metadata"
    assert uc_ids == set(uc_metadata["subject_id"]), "UC subject IDs do not match between proteomics and metadata"

    # conduct QC and imputation for each dataset and disease separately
    raw_dfs = {
        'ibdome_cd': cd_ibdome_proteomics,
        'ibdome_uc': uc_ibdome_proteomics,
        'ukb_cd': cd_ukb_proteomics,
        'ukb_uc': uc_ukb_proteomics
    }

    raw_features = ibdome_proteomics.columns[1:].tolist()  # exclude subject_id
    sorted_raw_features = sorted(raw_features, key=sort_key)

    with open(DATA_DIR / "raw_features.txt", "w") as f:
        for feature in sorted_raw_features:
            f.write(f"{feature}\n")

    print(f"Processing 4 datasets: ibdome_cd, ibdome_uc, ukb_cd, ukb_uc")

    """
    Preprocessing Steps:
        1. Load Proteomics Data for CD and UC
    """

    processed_dfs = {}
    for df_name, raw_proteomics in raw_dfs.items():
        disease = df_name.split("_")[1]  # Extract disease from dataframe name
        """
        QC
        """
        qc_threshold = 0.3

        print(f"QC with threshold: {qc_threshold}")

        # Sample QC: Remove samples with > 30% missing 
        sample_missingness = raw_proteomics.isnull().mean(axis=1)
        sample_index = sample_missingness[sample_missingness <= qc_threshold].index
        print(f"Keeping {len(sample_index)}/{len(raw_proteomics)}")

        raw_proteomics = raw_proteomics.loc[sample_index]
        print(f"Shape after sample QC filtering: {raw_proteomics.shape}")

        # exclude features (proteins) with > 30% missing values
        protein_missingness = raw_proteomics.isnull().mean(axis=0)
        protein_index = protein_missingness[protein_missingness <= qc_threshold].index
        print(f"Keeping {len(protein_index)}/{len(raw_proteomics.columns)}")

        raw_proteomics = raw_proteomics[protein_index]
        print(f"Shape after protein QC filtering: {raw_proteomics.shape}\n\n")

        """
        Imputation
        """
        print(f"IMPUTATION")
        impute_methods = ['mice', 'knn', 'median']
        imputed_features, significantly_changed = impute_process(
            methods=impute_methods,
            data=raw_proteomics,
            id="subject_id",
            feature_list=raw_proteomics.columns[1:].tolist(),
            fdr_method='bonferroni',
            alpha=0.01
        )

        print(f"Imputation completed. {len(imputed_features)} features imputed and kept after K-S test selection")
        print(f"Significantly changed features after imputation: {len(significantly_changed)}: {significantly_changed}")

        imputed_df = raw_proteomics[["subject_id"] +  list(imputed_features.keys())].copy()
        for f in imputed_features.keys():
            imputed_df[f] = imputed_features[f]


        features_after_impute = list(imputed_features.keys())
        print(f"Keeping {len(features_after_impute)} features after imputation")
        print(f"Data shape after imputation (including subject_id): {imputed_df.shape}\n\n")

        """
        Variance Filtering
        """
        print(f"VARIANCE FILTERING")
        final_features, variances, variance_threshold = variance_filtering(
            data=imputed_df,
            feature_list=features_after_impute,
            percentile=25
        )

        vf_df = imputed_df[["subject_id"] + final_features].copy()
        print(f"{len(final_features)} features kept after filtering\n\n")

        processed_dfs[df_name] = vf_df

    ibdome_cd_features = processed_dfs['ibdome_cd'].columns[1:].tolist()
    ibdome_uc_features = processed_dfs['ibdome_uc'].columns[1:].tolist()
    ukb_cd_features = processed_dfs['ukb_cd'].columns[1:].tolist()
    ukb_uc_features = processed_dfs['ukb_uc'].columns[1:].tolist()

    # common features across all datasets for CD and UC separately
    cd_features = list(set(ibdome_cd_features).intersection(set(ukb_cd_features)))
    uc_features = list(set(ibdome_uc_features).intersection(set(ukb_uc_features)))
    print(f"Common features between IBDome CD and UKB CD after preprocessing: {len(cd_features)}")
    print(f"Common features between IBDome UC and UKB UC after preprocessing: {len(uc_features)}")


    common_features = list(set(cd_features).intersection(set(uc_features)))
    print(f"Common features between CD and UC after preprocessing: {len(common_features)}")

    cd_only_features = list(set(cd_features) - set(uc_features))
    uc_only_features = list(set(uc_features) - set(cd_features))
    print(f"CD only features: {len(cd_only_features)}")
    print(f"{cd_only_features}")
    print(f"UC only features: {len(uc_only_features)}")
    print(f"{uc_only_features}")

    final_features = sorted(common_features, key=sort_key)

    with open(DATA_DIR / "final_features.txt", "w") as f:
        for feature in final_features:
            f.write(f"{feature}\n")


    # batch labels from metadata
    ibdome_metadata = load_data(source="ibdome", dataset="metadata", raw=True)

    ibdome_batch_mapping = {
        'ibdome_berlin': 0,
        'ibdome_erlangen': 1
    }

    batch_df = ibdome_metadata[["subject_id", "dataset"]].copy()

    for disease in ["cd", "uc"]:
        ibdome = processed_dfs[f"ibdome_{disease}"]
        ukb = processed_dfs[f"ukb_{disease}"]

        ibdome = ibdome[["subject_id"] + final_features].copy()
        ukb = ukb[["subject_id"] + final_features].copy()



        # merge ibdome with batch labels - ensure order is the same
        n_before_merge = len(ibdome)
        ibdome = ibdome.merge(batch_df, on="subject_id", how="inner")

        assert len(ibdome) == n_before_merge, (
            f"Number of samples changed after merging with batch labels for {disease.upper()}")

        batch_labels = ibdome["dataset"].map(ibdome_batch_mapping)
        assert batch_labels.isnull().sum() == 0, f"Batch labels contain NaN values for {disease.upper()}"

        # Stage 1: IBDome Combat (Berlin vs Erlangen)
        transposed = ibdome[final_features].T
        ibdome_corrected = pycombat_norm(
            counts=transposed,
            batch=batch_labels
        ).T
        assert list(ibdome_corrected.index) == list(range(len(ibdome))) or len(ibdome_corrected) == len(ibdome), (
        f"Number of samples changed after Combat for {disease.upper()}")


        ibdome_corrected.insert(0, "subject_id", ibdome["subject_id"].values)


        # Stage 2: IBDome vs UKB Combat
        combined = pd.concat([ibdome_corrected, ukb], ignore_index=True)
        combined_transposed = combined[final_features].T

        combined_batch_labels = ["ibdome"] * len(ibdome_corrected) + ["ukb"] * len(ukb)

        combined_corrected = pycombat_norm(
            counts=combined_transposed,
            batch=combined_batch_labels
        ).T

        combined_corrected.insert(0, "subject_id", combined["subject_id"].values)

        # new processed directory for each disease
        processed_dir = DATA_DIR / f"{disease.upper()}" / "processed"
        os.makedirs(processed_dir, exist_ok=True)


        combined_corrected.to_csv(processed_dir / "proteomics.csv", index=False)
        print(f"Saved {disease.upper()} processed proteomics data to {DATA_DIR / f'{disease.upper()}'}")
        print(f"Shape of {disease.upper()} processed proteomics data: {combined_corrected.shape}")


        # metadata for processed data
        disease_metadata = pd.read_csv(DATA_DIR / f"{disease.upper()}" / "raw" / "metadata.csv")
        print(f"Shape of {disease.upper()} raw metadata: {disease_metadata.shape}")
        disease_metadata = disease_metadata[disease_metadata["subject_id"].isin(combined_corrected["subject_id"])].copy()
        disease_metadata.to_csv(processed_dir / "metadata.csv", index=False)
        print(f"Shape of {disease.upper()} processed metadata: {disease_metadata.shape}")
        print(f"Saved {disease.upper()} processed metadata to {DATA_DIR / f'{disease.upper()}'}")

    print(f"Preprocessing completed") 

if __name__ == "__main__":
    main()