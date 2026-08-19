import torch 
import os
import random
import numpy as np
from pathlib import Path
SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SAVED_MODELS_DIR = PROJECT_ROOT/ "outputs" / "saved_models"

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