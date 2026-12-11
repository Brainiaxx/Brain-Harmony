"""Map Schaefer-400 7-network ROIs to 17-network ROIs via the fsaverage5 .annot files.
Writes schaefer400_7n_to_17n.csv with one row per 7-network ROI:
roi_7n, name_7n, roi_17n, name_17n, n_vertices, overlap
(ROI numbers 1-200 = left hemisphere, 201-400 = right hemisphere; overlap = fraction
of the 7n parcel's vertices that fall in the matched 17n parcel, 1.0 = identical parcel.)

https://nilearn.github.io/dev/modules/generated/nilearn.datasets.fetch_atlas_schaefer_2018.html
nilearn fetches from:
https://github.com/ThomasYeoLab/CBIG/blob/master/stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/Updates/Update_20190916_README.md
Annotation files are in:
https://github.com/ThomasYeoLab/CBIG/tree/master/stable_projects/brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/FreeSurfer5.3/fsaverage5/label
"""
import urllib.request
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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

#  --- Reorder the eigenmodes from 7-network to 17-network order ---
existing_eigenmodes = pd.read_csv("../brainharmony_pos_embed/schaefer400_roi_eigenmodes.csv", index_col=0)
existing_eigenmodes.index = df.roi_17n
existing_eigenmodes = existing_eigenmodes.sort_index()
existing_eigenmodes.index = ["ROI_"+str(roi) for roi in existing_eigenmodes.index]
existing_eigenmodes.to_csv("../brainharmony_pos_embed/schaefer400_roi_eigenmodes_17n.csv")

# --- Figure: (a) index of each parcel in both orders, (b) 7- vs 17-network assignment ---
df["net7"] = df.name_7n.str.split("_").str[2]
df["net17"] = df.name_17n.str.split("_").str[2]
order7 = ["Vis", "SomMot", "DorsAttn", "SalVentAttn", "Limbic", "Cont", "Default"]
order17 = ["VisCent", "VisPeri", "SomMotA", "SomMotB", "DorsAttnA", "DorsAttnB", "SalVentAttnA",
           "SalVentAttnB", "LimbicA", "LimbicB", "ContA", "ContB", "ContC", "DefaultA", "DefaultB",
           "DefaultC", "TempPar"]
colors = dict(zip(order7, ["#781286", "#4682B4", "#00760E", "#C43AFA", "#DCF8A4", "#E69422", "#CD3E4E"]))
fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1, 1.25]})
for n in order7:
    s = df[df.net7 == n]
    a.scatter(s.roi_7n, s.roi_17n, s=9, color=colors[n], label=n,
              edgecolor="k" if n == "Limbic" else "none", linewidth=0.3)
a.plot([1, 400], [1, 400], "k--", lw=0.8, alpha=0.5, label="same index")
a.axvline(200.5, color="grey", lw=0.5)
a.axhline(200.5, color="grey", lw=0.5)
a.set(xlabel="ROI index, 7-network order", ylabel="ROI index, 17-network order",
      xlim=(0, 401), ylim=(0, 401), title="(a) Index of the same parcel in both orders")
a.legend(fontsize=7, markerscale=1.5, loc="upper left")
ct = pd.crosstab(df.net7, df.net17).reindex(index=order7, columns=order17, fill_value=0)
b.imshow(ct.values, cmap="Blues")
for i in range(ct.shape[0]):
    for j in range(ct.shape[1]):
        if ct.values[i, j]:
            b.text(j, i, ct.values[i, j], ha="center", va="center", fontsize=7,
                   color="white" if ct.values[i, j] > ct.values.max() / 2 else "black")
b.set_xticks(range(len(order17)))
b.set_xticklabels(order17, rotation=60, ha="right", fontsize=8)
b.set_yticks(range(len(order7)))
b.set_yticklabels(order7, fontsize=8)
b.set(xlabel="17-network assignment", ylabel="7-network assignment",
      title="(b) Number of parcels per network pair")
plt.tight_layout()
plt.savefig("schaefer400_7n_vs_17n.png", dpi=200)

# --- How different are the geometric-harmonics encodings each ROI gets vs should get? ---
# Our time series are in 17-network order, so ROI i currently receives row i of the original
# (7-network) eigenmode file, but should receive row i of the reordered file.
current = pd.read_csv("../brainharmony_pos_embed/schaefer400_roi_eigenmodes.csv", index_col=0).values
correct = existing_eigenmodes.values
moved = df.sort_values("roi_17n").roi_7n.values != np.arange(1, 401)  # ROIs whose index changes
def cosine(a, b):
    return (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
cos_all = cosine(current, correct)
cos_smooth = cosine(current[:, 1:20], correct[:, 1:20])  # modes 2-20
print(f"\nCosine similarity, current vs correct encoding ({moved.sum()} ROIs whose index changes):")
for label, c in [("all 200 modes", cos_all), ("modes 2-20", cos_smooth)]:
    print(f"  {label}: mean {c[moved].mean():.3f}, median {np.median(c[moved]):.3f}, "
          f"min {c[moved].min():.3f}, max {c[moved].max():.3f}")
pd.DataFrame({"roi_17n": np.arange(1, 401), "moved": moved,
              "cos_all_modes": cos_all, "cos_modes_2_20": cos_smooth}) \
    .to_csv("eigenmode_mismatch_per_roi.csv", index=False)
fig, ax = plt.subplots(figsize=(6, 4))
ax.hist(cos_all[moved], bins=np.linspace(-1, 1, 41), color="#CD3E4E")
ax.axvline(1, color="k", ls="--", lw=0.8, label="identical encoding")
ax.set(xlabel="Cosine similarity of geometric-harmonics vectors (200 modes)", ylabel="Number of ROIs",
       title="Positional encoding each ROI gets vs should get")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig("eigenmode_mismatch_hist.png", dpi=200)