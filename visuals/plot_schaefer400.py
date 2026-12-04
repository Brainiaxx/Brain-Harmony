"""Schaefer 400 parcellation on the MNI152 template.

Filled color is the Yeo 17-network color from the atlas look-up table.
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


def _reserve_caption_space(fig, bottom: float, top: float) -> None:
    """Keep the slice row between the subtitle and the legend."""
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

    fig = plt.figure(figsize=(13.5, 6.4))
    display = plotting.plot_roi(
        img,
        cmap=atlas.lut,
        display_mode="z",
        cut_coords=CUTS,
        figure=fig,
        colorbar=False,
        annotate=True,
        draw_cross=False,
        black_bg=False,
        dim=-0.35,
        alpha=0.95,
        title=None,
    )
    add_parcel_boundaries(display, img)
    _reserve_caption_space(fig, bottom=0.22, top=0.84)

    fig.suptitle("Schaefer 400 parcellation", fontsize=14, y=0.98)
    fig.text(
        0.5,
        0.915,
        "Shade is the Yeo 17-network color (each parcel is a slightly different tint). "
        "Black lines are the 400 parcel boundaries.",
        ha="center",
        va="center",
        fontsize=9.5,
        color="#333333",
    )
    handles = network_legend(atlas.lut)
    handles.append(
        Line2D([0], [0], color="black", linewidth=1.2, label="Parcel boundary")
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=6,
        frameon=False,
        fontsize=8.5,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    print(OUT)


if __name__ == "__main__":
    main()
