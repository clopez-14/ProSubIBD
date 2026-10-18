import gseapy as gp
import os

from ibd.config import PROJECT_ROOT
from ibd.biological_analysis import DATABASES


gene_set_dir = PROJECT_ROOT / 'gene_sets'
os.makedirs(gene_set_dir, exist_ok=True)
for db_name in DATABASES.keys():
    gene_set_dict = gp.get_library(name=db_name, organism='Human')
    gp.parser.write_gmt(gene_set_dict, filename=gene_set_dir / f'{db_name}.gmt', name=db_name)