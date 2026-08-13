# internal imports
from ibd.config import SEED, set_seed, PROJECT_ROOT

# external
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

set_seed()

# inside src/ibd
STYLE_PATH = Path(__file__).parent / 'publication.mplstyle'


COLOR_MAIN = '#4C72B0'  # blue
COLOR_THRESHOLD = '#C44E52'  # red

def set_style():
    """
    Set the style for plots using a custom matplotlib style file.
    """
    plt.style.use(STYLE_PATH)