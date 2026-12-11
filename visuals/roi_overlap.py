"""Map Schaefer-400 7-network ROIs to 17-network ROIs via the fsaverage5 .annot files.
Writes schaefer400_7n_to_17n.csv with one row per 7-network ROI:
roi_7n, name_7n, roi_17n, name_17n, n_vertices, overlap
(ROI numbers 1-200 = left hemisphere, 201-400 = right hemisphere; overlap = fraction
of the 7n parcel's vertices that fall in the matched 17n parcel, 1.0 = identical parcel.)
"""
import urllib.request
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd

BASE = ("https://raw.githubusercontent.com/ThomasYeoLab/CBIG/master/stable_projects/"
        "brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/FreeSurfer5.3/fsaverage5/label/")
OUT_DIR = Path("annots")
OUT_DIR.mkdir(exist_ok=True)

def load(hemi, nets):
    fname = f"{hemi}.Schaefer2018_400Parcels_{nets}Networks_order.annot"
    path = OUT_DIR / fname
    if not path.exists():
        urllib.request.urlretrieve(BASE + fname, path)
    labels, _, names = nib.freesurfer.read_annot(str(path))
    return labels, [n.decode() for n in names]  # labels: 0 = medial wall, 1..200 = parcels

rows = []
for hemi, offset in [("lh", 0), ("rh", 200)]:
    lab7, names7 = load(hemi, 7)
    lab17, names17 = load(hemi, 17)
    for p in range(1, 201):
        verts = lab7 == p
        matched, counts = np.unique(lab17[verts], return_counts=True)
        best = matched[np.argmax(counts)]
        rows.append({
            "roi_7n": p + offset, "name_7n": names7[p],
            "roi_17n": int(best) + offset, "name_17n": names17[best],
            "n_vertices": int(verts.sum()), "overlap": counts.max() / verts.sum(),
        })

df = pd.DataFrame(rows)
df.to_csv("schaefer400_7n_to_17n.csv", index=False)
print(df.head(10).to_string(index=False))
print(f"\nOne-to-one mapping: {df.roi_17n.nunique() == 400}")
print(f"Min overlap: {df.overlap.min():.3f}")
print(f"ROIs with the same number in both orders: {(df.roi_7n == df.roi_17n).sum()} / 400")

existing_eigenmodes = pd.read_csv("../brainharmony_pos_embed/schaefer400_roi_eigenmodes.csv", index_col=0)
existing_eigenmodes.index = df.roi_17n
existing_eigenmodes.sort_index(inplace=True)
existing_eigenmodes.index = ["ROI_"+str(roi) for roi in existing_eigenmodes.index]
existing_eigenmodes.to_csv("../brainharmony_pos_embed/schaefer400_roi_eigenmodes_17n.csv")