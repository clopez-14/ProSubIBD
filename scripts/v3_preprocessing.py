"""
Combining UKB CD and IBDome CD data for discovery (same with UC)
    - CD and UC cohorts are processed separately -> proteins are merged after preprocessing so
    that the same protein panel is used for both cohorts
"""

from ibd.config import PROJECT_ROOT
from ibd.data import load_data


import pandas as pd

import os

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


cd_proteomics.to_csv(raw_cd_dir / "proteomics.csv", index=False)
uc_proteomics.to_csv(raw_uc_dir / "proteomics.csv", index=False)

print(f"Saved CD and UC proteomics data to {DATA_DIR}")


"""
Preprocessing Steps:
    1. Load Proteomics Data for CD and UC
"""

for disease in ["cd", "uc"]:
    raw_dir = DATA_DIR / disease / "raw"
    processed_dir = DATA_DIR / disease / "processed"
    os.makedirs(processed_dir, exist_ok=True)

    proteomics = pd.read_csv(raw_dir / "proteomics.csv")

    """
    QC
    """