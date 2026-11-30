from ibd.config import PROJECT_ROOT

import numpy as np

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import seaborn as sns
from itertools import combinations
import json

out_dir = PROJECT_ROOT / "outputs" / "model_results"
ibdome_summary_path = out_dir / "ibdome_CD_seed_summaries.json"
ukb_summary_path = out_dir / "ukb_CD_seed_summaries.json"

with open(ibdome_summary_path, "r") as f:
    ibdome_summary = json.load(f)

with open(ukb_summary_path, "r") as f:
    ukb_summary = json.load(f)

ibdome_k_values = ibdome_summary["consensus_k_values"]
ukb_k_values = ukb_summary["consensus_k_values"]

colour_palette = {
    'ibdome': ('#B71C1C'),
    'ukb': ('#0D47A1')
}


def plot_k_distribution(k_by_cohort, colours, proportion=False, out_path=None):
    """
    k_by_cohort: dict {label: list_of_k_values}, e.g. {'IBDome': ibdome_k_values, 'UK Biobank': ukb_k_values}
    proportion: True to plot % of runs (useful when cohorts have different n_runs, e.g. 22 vs 25)
    """
    all_k = np.concatenate([np.asarray(v) for v in k_by_cohort.values()])
    ks = np.arange(all_k.min(), all_k.max() + 1)            # every integer in range, even if count is 0

    n = len(k_by_cohort)
    width = 0.8 / n
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, (name, values) in enumerate(k_by_cohort.items()):
        values = np.asarray(values)
        counts = np.array([(values == k).sum() for k in ks], dtype=float)
        if proportion:
            counts = counts / len(values) * 100
        offset = (i - (n - 1) / 2) * width
        ax.bar(ks + offset, counts, width=width, color=colours[name], edgecolor='black',
               label=f'{name} (n = {len(values)} runs)')

    ax.set_xticks(ks)                                        # integer ticks only
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(integer=not proportion))
    ax.set_xlabel('Consensus k', fontsize=12)
    ax.set_ylabel('% of runs' if proportion else 'Number of runs', fontsize=12)
    ax.set_ylim(bottom=0, top=100)
    ax.set_title('Consensus k across seeds', fontsize=14, fontweight='bold')
    ax.legend(frameon=False)
    # ax.spines[['top', 'right']].set_visible(False)
    plt.tight_layout()
    if out_path:
        plt.savefig(out_path, dpi=600, bbox_inches='tight', facecolor='white')
    plt.close()
    return fig, ax
k_by_cohort = {'IBDome': ibdome_k_values, 'UK Biobank': ukb_k_values}

plot_k_distribution(k_by_cohort,
                    colours=dict(zip(k_by_cohort, [colour_palette['ibdome'], colour_palette['ukb']])),
                    proportion=True, out_path=out_dir / 'k_distribution.png')

# boxplot of pac values per k
ibdome_pac_values = ibdome_summary["pac_values"]
ukb_pac_values = ukb_summary["pac_values"]
fig, axes = plt.subplots(1, 2, figsize=(14, 8))
for col, (pac_values, cohort_name) in enumerate([(ibdome_pac_values, "IBDome"), (ukb_pac_values, "UK Biobank")]):
    ax = axes[col]
    per_k_values = {}
    unique_k_values = sorted(set(ibdome_k_values if cohort_name == "IBDome" else ukb_k_values))
    for k in unique_k_values:
        values_for_k = [value for k1, value in zip(ibdome_k_values if cohort_name == "IBDome" else ukb_k_values, pac_values) if k1==k]
        if values_for_k:  # Only plot if there are values for this k
            per_k_values[k] = values_for_k

    print(f"{cohort_name}: Plotting PAC Values by k")
    for k, values in per_k_values.items():
        print(f"k={k}: {len(values)} values, mean={np.mean(values):.4f}, std={np.std(values):.4f}")

    sns.boxplot(data=[per_k_values[k] for k in per_k_values.keys()], ax=ax, palette=[colour_palette['ibdome'] if cohort_name == "IBDome" else colour_palette['ukb']] * len(per_k_values))
    ax.set_xticklabels(per_k_values.keys())
    ax.set_title(f"{cohort_name}", fontsize=22, fontweight='bold')
    ax.set_ylabel("PAC Value", fontsize=20)
    ax.set_xlabel("Consensus k Value", fontsize=20)
    ax.set_ylim(bottom=0, top=1)
    ax.tick_params(axis='both', which='major', labelsize=18)
fig.suptitle("Boxplot of PAC Values by Cohort", fontsize=24, fontweight='bold')

plt.tight_layout()
plt.savefig(out_dir / "pac_values_boxplot.png", dpi=600, bbox_inches='tight', facecolor='white')
plt.close()
# ari and nmi between labels for each k value
ibdome_k_pairs = list(combinations(ibdome_k_values, 2))
ukb_k_pairs = list(combinations(ukb_k_values, 2))

ibdome_pairwise_ari = ibdome_summary["pairwise_ari_values"]
ibdome_pairwise_nmi = ibdome_summary["pairwise_nmi_values"]
ukb_pairwise_ari = ukb_summary["pairwise_ari_values"]
ukb_pairwise_nmi = ukb_summary["pairwise_nmi_values"]

# ensure same length
assert len(ibdome_k_pairs) == len(ibdome_pairwise_ari) == len(ibdome_pairwise_nmi)
assert len(ukb_k_pairs) == len(ukb_pairwise_ari) == len(ukb_pairwise_nmi)

# for each unique k value, plot the ari values against the other k values
# left: ibdome, right: ukb, boxplot of ari values for each k value
# top: ari values, bottom: nmi values
fig, axes = plt.subplots(2, 2, figsize=(20, 14))
for row, col in [(0, 0), (0, 1), (1, 0), (1, 1)]:
    if col == 0:
        k_values = ibdome_k_values
        k_pairs = ibdome_k_pairs
        pairwise_values = ibdome_pairwise_ari if row == 0 else ibdome_pairwise_nmi
        title_prefix = "IBDome"
    else:
        k_values = ukb_k_values
        k_pairs = ukb_k_pairs
        pairwise_values = ukb_pairwise_ari if row == 0 else ukb_pairwise_nmi
        title_prefix = "UK-B"

    if row == 0:
        ylabel = "ARI Value"
        y_bottom = -1
    else:
        ylabel = "NMI Value"
        y_bottom = 0

    per_k_values = {}
    unique_k_values = sorted(set(k_values))
    for k in unique_k_values:
        values_for_k = [value for (k1, k2), value in zip(k_pairs, pairwise_values) if k1 == k and k2 == k]
        if values_for_k:  # Only plot if there are values for this k
            per_k_values[k] = values_for_k

    print(f"{title_prefix}: Plotting {ylabel} Values by k")
    for k, values in per_k_values.items():
        print(f"k={k}: {len(values)} values, mean={np.mean(values):.4f}, std={np.std(values):.4f}")

    ax = axes[row, col]
    ks = list(per_k_values.keys())
    sns.boxplot(data=[per_k_values[k] for k in ks], ax=ax, palette=[colour_palette['ibdome'] if col == 0 else colour_palette['ukb']] * len(per_k_values))
    ax.set_xticklabels(ks)
    ax.set_ylim(bottom=y_bottom, top=1)
    ax.set_title(f"{title_prefix}: {ylabel} Values by k", fontsize=22, fontweight='bold')
    ax.set_xlabel("Consensus k Value", fontsize=20)
    ax.set_ylabel(ylabel, fontsize=20)
    ax.tick_params(axis='both', which='major', labelsize=18)

fig.suptitle("Pairwise ARI and NMI Values by k", fontsize=24, fontweight='bold')

plt.tight_layout()
plt.savefig(out_dir / "per_k_pairwise_ari_nmi_boxplots.png", dpi=600, bbox_inches='tight', facecolor='white')
plt.close()


# for each unique k value, plot ari vs batch labels, below nmi vs batch labels -- only for IBDome
ibdome_ari_batch_values = ibdome_summary["ari_consensus_vs_batch_values"]
ibdome_nmi_batch_values = ibdome_summary["nmi_consensus_vs_batch_values"]

fig, axes = plt.subplots(1, 2, figsize=(14, 8))
# left: ari vs batch, right: nmi vs batch
for col, (vs_batch_values, ylabel) in enumerate([(ibdome_ari_batch_values, "ARI Value"), (ibdome_nmi_batch_values, "NMI Value")]):
    per_k_values = {}
    unique_k_values = sorted(set(ibdome_k_values))
    for k in unique_k_values:
        values_for_k = [value for k1, value in zip(ibdome_k_values, vs_batch_values) if k1==k]
        if values_for_k:  # Only plot if there are values for this k
            per_k_values[k] = values_for_k

    print(f"Plotting {ylabel} vs batch labels for IBDome")
    for k, values in per_k_values.items():
        print(f"k={k}: {len(values)} values, mean={np.mean(values):.4f}, std={np.std(values):.4f}")

    ax = axes[col]
    sns.boxplot(data=[per_k_values[k] for k in per_k_values.keys()], ax=ax, palette=[colour_palette['ibdome']] * len(per_k_values))
    ax.set_xticklabels(per_k_values.keys())
    if col == 0:
        ax.set_ylim(bottom=-1, top=1)
    else:
        ax.set_ylim(bottom=0, top=1)
    ax.set_title(f"{ylabel}s by k", fontsize=22, fontweight='bold')
    ax.set_xlabel("Consensus k Value", fontsize=20)
    ax.set_ylabel(ylabel, fontsize=20)
    ax.tick_params(axis='both', which='major', labelsize=18)

fig.suptitle("IBDome: Pairwise ARI and NMI Values by k vs Batch Labels", fontsize=24, fontweight='bold')
plt.tight_layout()
plt.savefig(out_dir / "ibdome_per_k_pairwise_ari_nmi_vs_batch_boxplots.png", dpi=600, bbox_inches='tight', facecolor='white')
plt.close()

print(f"\n\n\n")