import torch 
import os
import random
import numpy as np
from pathlib import Path
SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parents[2]

IBDOME_RAW_DIR = PROJECT_ROOT / "data" / "ibdome" / "raw"
IBDOME_PROCESSED_DIR = PROJECT_ROOT / "data" / "ibdome" / "preprocessed"

IBDOME_RAW_PROTEOMICS_DATA_CSV = IBDOME_RAW_DIR / "IBDome_olink_proteomics_v1.0.3.csv"
IBDOME_RAW_METADATA_CSV = IBDOME_RAW_DIR / "IBDome_olink_proteomics_metadata_v1.0.3.csv"
IBDOME_RAW_FTS_PROTEOMICS_CSV = IBDOME_RAW_DIR / "raw_fts_proteomics.csv"
IBDOME_METADATA_CSV = IBDOME_RAW_DIR / "subject_level_metadata.csv"
IBDOME_SUBJECT_SAMPLE_MAPPING_CSV = IBDOME_RAW_DIR / "subject_sample_mapping.csv"
IBDOME_SUBJECT_LEVEL_METADATA_CSV = IBDOME_RAW_DIR / "subject_level_metadata.csv"

IBDOME_PROCESSED_FTS_DATA_CSV = IBDOME_PROCESSED_DIR / "fts_scaled_and_imputed.csv"


OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SAVED_MODELS_DIR = OUTPUTS_DIR / "saved_models"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# central seed function, import for all 
def set_seed(seed: int= SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # required for cuBLAS determinism

    random.seed(seed)
    np.random.seed(seed)


    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # forces determinstic ops, warns if a non-deterministic op is used (e.g. some sparse operations
    torch.use_deterministic_algorithms(True, warn_only=True)


set_seed() 

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")