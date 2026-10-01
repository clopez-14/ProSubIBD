"""
Combining UKB CD and IBDome CD data for discovery (same with UC)
    - CD and UC cohorts are processed separately -> proteins are merged after preprocessing so
    that the same protein panel is used for both cohorts
"""

from ibd.config import PROJECT_ROOT
from ibd.data import load_data
from ibd.preprocessing import (impute_process, variance_filtering)


import pandas as pd

import re

import os

def sort_key(name):
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', name)]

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
# ukb 0: female, 1: male
ukb_metadata['sex'] = ukb_metadata['sex'].map({0: "female", 1: "male"}) # match ibdome sex column

# common vars
common_vars = ['age', 'sex']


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
raw_cd_dir = DATA_DIR / "cd" / "raw"
raw_uc_dir = DATA_DIR / "uc" / "raw"

os.makedirs(raw_cd_dir, exist_ok=True)
os.makedirs(raw_uc_dir, exist_ok=True)

cd_metadata.to_csv(raw_cd_dir / "metadata.csv", index=False)
uc_metadata.to_csv(raw_uc_dir / "metadata.csv", index=False)

print(f"Saved CD and UC metadata to {DATA_DIR}")


# load proteomics data for CD and UC
ibdome_proteomics = load_data(source="ibdome", dataset="proteomics", raw=True)
ukb_proteomics = load_data(source="ukb", dataset="proteomics", raw=True)
ukb_proteomics = ukb_proteomics.rename(columns={"id": "subject_id"})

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


cd_proteomics = pd.concat([cd_ibdome_proteomics, cd_ukb_proteomics], ignore_index=True)
uc_proteomics = pd.concat([uc_ibdome_proteomics, uc_ukb_proteomics], ignore_index=True)

# ensure proteomics and metadata have the same subjects - check otherwise raise error
if not set(cd_proteomics["subject_id"]).issubset(set(cd_metadata["subject_id"])):
    missing_subjects = set(cd_proteomics["subject_id"]) - set(cd_metadata["subject_id"])
    raise ValueError(f"Subjects in CD proteomics data not found in CD metadata: {missing_subjects}")

if not set(uc_proteomics["subject_id"]).issubset(set(uc_metadata["subject_id"])):
    missing_subjects = set(uc_proteomics["subject_id"]) - set(uc_metadata["subject_id"])
    raise ValueError(f"Subjects in UC proteomics data not found in UC metadata: {missing_subjects}")

# reorder columns to have subject_id first followed by proteins in alphabetical order
features = sorted([col for col in cd_proteomics.columns if col != "subject_id"], key=sort_key)
cd_proteomics = cd_proteomics[["subject_id"] + features]
uc_proteomics = uc_proteomics[["subject_id"] + features]

cd_proteomics.to_csv(raw_cd_dir / "proteomics.csv", index=False)
uc_proteomics.to_csv(raw_uc_dir / "proteomics.csv", index=False)

with open(DATA_DIR / "raw_features.txt", "w") as f:
    for feature in features:
        f.write(f"{feature}\n")

print(f"Saved CD and UC proteomics data to {DATA_DIR}")


"""
Preprocessing Steps:
    1. Load Proteomics Data for CD and UC
"""

dfs = {}
for disease in ["cd", "uc"]:
    raw_dir = DATA_DIR / disease / "raw"
    processed_dir = DATA_DIR / disease / "processed"
    os.makedirs(processed_dir, exist_ok=True)

    raw_proteomics = pd.read_csv(raw_dir / "proteomics.csv")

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

    dfs[disease] = vf_df

cd_features = dfs["cd"].columns[1:].tolist()
uc_features = dfs["uc"].columns[1:].tolist()

common_features = list(set(cd_features).intersection(set(uc_features)))
print(f"Common features between CD and UC after preprocessing: {len(common_features)}")

cd_only_features = list(set(cd_features) - set(uc_features))
uc_only_features = list(set(uc_features) - set(cd_features))
print(f"CD only features: {len(cd_only_features)}")
print(f"{cd_only_features}")
print(f"UC only features: {len(uc_only_features)}")
print(f"{uc_only_features}")

final_features = sorted(common_features, key=sort_key)

processed_dir = DATA_DIR / "processed"
os.makedirs(processed_dir, exist_ok=True)
with open(processed_dir / "final_features.txt", "w") as f:
    for feature in final_features:
        f.write(f"{feature}\n")


for disease in ['cd', 'uc']:
    processed_dir = DATA_DIR / disease / "processed"

    df = dfs[disease]
    df = df[["subject_id"] + final_features].copy()
    df.to_csv(processed_dir / "proteomics.csv", index=False)
    print(f"Saved {disease.upper()} processed proteomics data to {processed_dir}")
    print(f"Shape of {disease.upper()} processed proteomics data: {df.shape}")

print(f"Preprocessing completed") 