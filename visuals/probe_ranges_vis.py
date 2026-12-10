import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from pathlib import Path

plt.rcParams.update({"font.family": "serif", "font.size": 9})

# Test accuracy (%) per seed [0, 42, 173]
results = {
    "fMRI correlations":   [70.8, 68.8, 66.7],
    "Cropped T1":          [50.0, 60.4, 60.4],
    "fMRI encoder tokens": [52.1, 55.2, 46.9],
    "T1 encoder tokens":   [51.0, 54.2, 53.1],
    "Joint token means":   [56.2, 53.1, 46.9],
    # Head-only finetune, best validation F1 epoch (jobs 212209, 212208, 212207)
    "Joint finetune":      [47.9, 54.2, 53.1],
}

# (panel title, (paper model, mean, std), series in panel, light colour, dark colour)
panels = [
    ("Structural", ("BrainHarmonix-S", 56.29, 6.32),
     ["Cropped T1", "T1 encoder tokens"], "#E8A0BF", "#B0457A"),
    ("Functional", ("BrainHarmonix-F", 57.39, 1.38),
     ["fMRI correlations", "fMRI encoder tokens"], "#9CC9E8", "#2E6F9E"),
    ("Multi-modal", ("BrainHarmonix", 63.13, 4.31),
     ["Joint token means", "Joint finetune"], "#B9E3C6", "#3C8D5A"),
]

CHANCE = 50

fig, axes = plt.subplots(
    1, len(panels), figsize=(8.4, 2.4), sharey=True,
    gridspec_kw={"width_ratios": [len(p[2]) if len(p[2]) > 1 else 1.3 for p in panels]},
)

for ax, (title, (paper_name, mean, std), names, light, dark) in zip(axes, panels):
    # Paper mean +- std band
    ax.axhspan(mean - std, mean + std, color=light, alpha=0.55, lw=0)
    ax.axhline(mean, color=dark, lw=1, ls="--")
    ax.axhline(CHANCE, color="grey", lw=0.8, ls=":")

    # Min-max bar, individual seeds (hollow) and mean (filled)
    for x, name in enumerate(names):
        vals = np.array(results[name])
        ax.vlines(x, vals.min(), vals.max(), color=dark, lw=2.2, capstyle="round")
        ax.scatter([x] * len(vals), vals, s=14, color="white", edgecolor=dark, lw=1, zorder=3)
        ax.scatter([x], [vals.mean()], s=45, color=dark, zorder=4)

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace(" ", "\n", 1) for n in names])
    ax.set_xlim(-0.6, len(names) - 0.4)
    ax.set_title(title, fontweight="bold", color=dark)
    ax.text(len(names) - 0.45, mean + std + 0.4, f"{paper_name}\n{mean:.1f} ± {std:.1f}",
            ha="right", va="bottom", fontsize=7, color=dark)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)

axes[0].set_ylabel("Test accuracy (%)")
axes[0].set_ylim(44, 76)
axes[0].text(-0.55, CHANCE + 0.4, "chance", fontsize=7, color="grey")

legend_handles = [
    Patch(color="grey", alpha=0.3, label="Paper mean ± std"),
    Line2D([], [], color="k", marker="o", ls="-", label="Min–max, mean (●), seeds (○)"),
]
fig.legend(handles=legend_handles, loc="lower center", ncol=2, frameon=False,
           fontsize=7.5, bbox_to_anchor=(0.5, -0.08))

fig.tight_layout()
fig.savefig(Path(__file__).with_name("accuracy_ranges.png"), dpi=220, bbox_inches="tight")