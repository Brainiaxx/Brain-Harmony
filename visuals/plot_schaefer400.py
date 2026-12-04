"""Schaefer 400 parcellation on the MNI152 template.

Each parcel is filled with one flat Yeo 17-network color.
Black lines are the boundaries of the 400 individual parcels.

    python visuals/plot_schaefer400.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from nilearn import datasets, plotting

OUT = Path(__file__).resolve().parent / "schaefer400_parcellation.png"

# Axial slices (mm) that walk from ventral to dorsal cortex.
CUTS = [-28, -12, 0, 12, 28, 48]

NETWORK_NAMES = {
    "VisCent": "Visual central",
    "VisPeri": "Visual peripheral",
    "SomMotA": "Somatomotor A",
    "SomMotB": "Somatomotor B",
    "DorsAttnA": "Dorsal attention A",
    "DorsAttnB": "Dorsal attention B",
    "SalVentAttnA": "Salience / ventral attn A",
    "SalVentAttnB": "Salience / ventral attn B",
    "LimbicA": "Limbic A",
    "LimbicB": "Limbic B",
    "ContA": "Control A",
    "ContB": "Control B",
    "ContC": "Control C",
    "DefaultA": "Default A",
    "DefaultB": "Default B",
    "DefaultC": "Default C",
    "TempPar": "Temporoparietal",
}


def network_of(label: str) -> str:
    """17Networks_LH_VisCent_ExStr_1 -> VisCent."""
    return str(label).split("_")[2]


def add_parcel_boundaries(display, img, linewidths: float = 0.45) -> None:
    data = np.asanyarray(img.dataobj)
    for label in np.unique(data):
        if label == 0:
            continue
        mask = nib.Nifti1Image((data == label).astype(np.int8), img.affine)
        display.add_contours(
            mask,
            levels=[0.5],
            colors=["black"],
            linewidths=linewidths,
        )


def solid_network_lut(lut):
    """One color per Yeo network. Per-parcel tints just add noise at this scale."""
    out = lut.copy()
    canon = {}
    for i, row in out.iterrows():
        if int(row["index"]) == 0:
            continue
        name = network_of(row["name"])
        color = canon.setdefault(name, row["color"])
        out.at[i, "color"] = color
    return out


def _reserve_caption_space(fig, bottom: float, top: float) -> None:
    """Keep the slice row between the title and the legend."""
    axes = [ax for ax in fig.axes if ax.get_visible()]
    boxes = [ax.get_position() for ax in axes]
    y0 = min(box.y0 for box in boxes)
    y1 = max(box.y1 for box in boxes)
    span = y1 - y0
    new_span = top - bottom
    for ax, box in zip(axes, boxes):
        rel0 = (box.y0 - y0) / span
        rel_h = box.height / span
        ax.set_position(
            [box.x0, bottom + rel0 * new_span, box.width, rel_h * new_span]
        )


def network_legend(lut) -> list[Patch]:
    seen = {}
    for _, row in lut.iterrows():
        if int(row["index"]) == 0:
            continue
        name = network_of(row["name"])
        seen.setdefault(name, row["color"])
    return [
        Patch(
            facecolor=color,
            edgecolor="black",
            linewidth=0.4,
            label=NETWORK_NAMES.get(name, name),
        )
        for name, color in seen.items()
    ]


def main() -> None:
    atlas = datasets.fetch_atlas_schaefer_2018(
        n_rois=400,
        yeo_networks=17,
        resolution_mm=2,
    )
    img = nib.load(atlas.maps)
    lut = solid_network_lut(atlas.lut)

    fig = plt.figure(figsize=(14.2, 6.6))
    display = plotting.plot_roi(
        img,
        cmap=lut,
        display_mode="z",
        cut_coords=CUTS,
        figure=fig,
        colorbar=False,
        annotate=False,
        draw_cross=False,
        black_bg=False,
        dim=-0.35,
        alpha=0.95,
        title=None,
    )
    display.annotate(left_right=True, positions=True, size=18)
    add_parcel_boundaries(display, img)
    # Nilearn repositions the slices from display.rect on every draw.
    bottom, top = 0.48, 0.88
    display.rect = (0.0, bottom, 1.0, top)
    _reserve_caption_space(fig, bottom=bottom, top=top)

    fig.suptitle("Schaefer 400 parcellation", fontsize=22, y=0.96)
    handles = network_legend(lut)
    handles.append(
        Line2D([0], [0], color="black", linewidth=2.0, label="Parcel boundary")
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=14,
        handlelength=1.6,
        handleheight=1.1,
        columnspacing=1.2,
        labelspacing=0.55,
        bbox_to_anchor=(0.5, 0.46),
    )
    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    print(OUT)


if __name__ == "__main__":
    main()
