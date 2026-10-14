import torch 
import os
import random
import numpy as np
from pathlib import Path

SEED = 42
SEEDS = [10*(1+i) for i in range (0, 9)] # list with seeds with difference of 10, for example: [1, 11, 21, 31, 41, 51, 61, 71, 81, 91]
SEED_10 = [1, SEED, 20, 30, 50, 60, 70, 80, 90, 99]
SEED_25 = SEED_10 + [x*10 for x in SEED_10] + [x*100 for x in SEED_10[:5]]

SEED_100 = SEED_10 + [x*(10**i) for i in range(1, 10) for x in SEED_10]

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SAVED_MODELS_DIR = PROJECT_ROOT/ "outputs" / "saved_models"


# Map for IBDome Protein Panel (92 proteins) to HGNC gene symbols (UKB proteomics data uses HGNC gene symbols)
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


# central seed function, import for all scripts to ensure reproducibility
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