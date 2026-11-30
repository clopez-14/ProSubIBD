# internal imports
from ibd.config import set_seed

# external
from PIL import Image
import matplotlib.pyplot as plt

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

def label_venn_regions(v, sets, region_ids, font_size=12):
        for region_id in region_ids:
            in_sets = [sets[i] for i, bit in enumerate(region_id) if bit == '1']
            out_sets = [sets[i] for i, bit in enumerate(region_id) if bit == '0']

            region_items = set.intersection(*in_sets) if in_sets else set()
            for s in out_sets:
                region_items -= s

            label_obj = v.get_label_by_id(region_id)
            if label_obj is None:
                continue # empty region, no label
            label_obj.set_text("\n".join(sorted(region_items)) if region_items else "")
            label_obj.set_fontsize(font_size)

def save_as_cmyk_tiff(fig, path, dpi=600):
    """
    Save a matplotlib figure as a CMYK TIFF image.
    """
    fig.savefig(path, dpi=dpi, bbox_inches="tight", format="tiff",
                pil_kwargs={"compression": "tiff_lzw"})
    img = Image.open(path).convert("RGB")  # drop the alpha channel first
    img.convert("CMYK").save(path, dpi=(dpi, dpi), compression="tiff_lzw")