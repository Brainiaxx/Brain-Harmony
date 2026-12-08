"""Linear probe along the ABIDE pipeline.

The same classifier is fit on each representation, for one split seed:

  fmri        correlation between the 400 Schaefer regions, one number per pair
  t1          the cropped T1 the encoder receives, averaged in 8-voxel blocks
  fmri_embed  mean of the fMRI encoder tokens, with padded time steps dropped
  t1_embed    mean of the T1 encoder tokens
  joint       those two means joined into one vector

The separate probes and the joint probe read the same stage-0 npz.

A raw T1 is millions of voxels, so the probe cannot use every voxel. The
block average is the same cropped volume, just coarser. Embeddings are the
files written by stage 0, one npz per subject.

The penalty is chosen by five-fold cross-validation inside the training
split. Seeds 42 and 173 are written next to seed 0 with the same
site-and-diagnosis rule, using the people already listed in seed 0.

Run from the repo root:

    python scripts/probe_abide_embeddings.py --stage fmri --seed 0
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

N_ROIS = 400
UPPER = np.triu_indices(N_ROIS, k=1)
PENALTIES = np.logspace(-3, 1, 5)
SEEDS = (0, 42, 173)
# Matches the pad in ABIDE_T1_Dataset.load_t1, then the center crop to the
# encoder input. 160/8, 192/8 and 160/8 are the block-average grid.
T1_PAD = [(6, 9), (2, 4), (0, 22)]
T1_CROP = (160, 192, 160)
T1_BLOCK = 8


def subject_id(item):
    return item["id"].split("/")[-1].split("-")[-1]


def series_path(fmri_dir, sid):
    return fmri_dir / sid / f"{sid}_Schaefer17n400p.csv.gz"


def t1_path(t1_dir, sid):
    path = t1_dir / f"{sid}_T1.nii.gz"
    if path.exists():
        return path
    # Same fallback as ABIDE_T1_Dataset when the id still has a prefix.
    return t1_dir / f"{sid[2:]}_T1.nii.gz"


def embed_path(embed_dir, item):
    return embed_dir / f"{item['id'].replace('/', '~')}.npz"


def connectome(path):
    series = pd.read_csv(path).iloc[:, 1:].to_numpy(np.float64)
    if series.shape[0] != N_ROIS:
        raise ValueError(f"{path} has {series.shape[0]} rows, expected {N_ROIS}")
    empty = int(np.sum(~np.isfinite(series).any(axis=1) | np.all(series == 0, axis=1)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        corr = np.corrcoef(series)
    corr[~np.isfinite(corr)] = 0
    features = np.arctanh(np.clip(corr[UPPER], -0.999, 0.999))
    return features, empty, series.shape[1]


def crop_center(data, out_sp):
    """Same crop as datasets.datasets.crop_center."""
    in_sp = data.shape
    x_crop = int((in_sp[-1] - out_sp[-1]) / 2)
    y_crop = int((in_sp[-2] - out_sp[-2]) / 2)
    z_crop = int((in_sp[-3] - out_sp[-3]) / 2)
    return data[x_crop:-x_crop, y_crop:-y_crop, z_crop:-z_crop]


def t1_blocks(path):
    import nibabel as nib

    img = np.pad(nib.load(str(path)).get_fdata(), T1_PAD, mode="constant")
    img = (img - img.mean()) / (img.std() + 1e-9)
    img = crop_center(img, T1_CROP)
    if tuple(img.shape) != T1_CROP:
        raise ValueError(f"{path} cropped to {img.shape}, expected {T1_CROP}")
    block = T1_BLOCK
    shape = tuple(size // block for size in img.shape)
    trimmed = img[: shape[0] * block, : shape[1] * block, : shape[2] * block]
    blocks = trimmed.reshape(shape[0], block, shape[1], block, shape[2], block)
    return blocks.mean(axis=(1, 3, 5)).ravel()


def encoder_means(path):
    """Mean fMRI tokens, with padding dropped, and mean T1 tokens."""
    arr = np.load(path)
    data = arr["data"]
    if data.ndim == 3 and data.shape[0] == 1:
        data = data[0]
    mask = np.squeeze(arr["attn_mask"]).astype(bool)
    if mask.shape[0] > data.shape[0]:
        raise ValueError(
            f"{path} attention mask has length {mask.shape[0]} "
            f"but the embedding has {data.shape[0]} tokens"
        )
    fmri = data[: mask.shape[0]]
    t1 = data[mask.shape[0] :]
    if not np.any(mask):
        raise ValueError(f"{path} attention mask is empty")
    if t1.shape[0] == 0:
        raise ValueError(f"{path} has no T1 tokens after the fMRI tokens")
    return fmri[mask].mean(axis=0), t1.mean(axis=0)


def feature_of(stage, item, fmri_dir, t1_dir, embed_dir):
    sid = subject_id(item)
    if stage == "fmri":
        path = series_path(fmri_dir, sid)
        if not path.exists():
            return None
        vector, empty, length = connectome(path)
        return vector, empty, length
    if stage == "t1":
        path = t1_path(t1_dir, sid)
        if not path.exists():
            return None
        return t1_blocks(path), 0, 0
    path = embed_path(embed_dir, item)
    if not path.exists():
        return None
    fmri_mean, t1_mean = encoder_means(path)
    if stage == "fmri_embed":
        return fmri_mean, 0, 0
    if stage == "t1_embed":
        return t1_mean, 0, 0
    return np.concatenate([fmri_mean, t1_mean]), 0, 0


def load_split(stage, samples, fmri_dir, t1_dir, embed_dir):
    features = []
    labels = []
    empty_rows = []
    lengths = []
    missing = []
    for item in samples:
        built = feature_of(stage, item, fmri_dir, t1_dir, embed_dir)
        if built is None:
            missing.append(item["id"])
            continue
        vector, empty, length = built
        features.append(vector)
        labels.append(int(item["label"]) - 1)
        empty_rows.append(empty)
        lengths.append(length)
    if missing:
        preview = ", ".join(missing[:5])
        kind = {
            "fmri": "time series",
            "t1": "T1 images",
            "fmri_embed": "embedding files",
            "t1_embed": "embedding files",
            "joint": "embedding files",
        }[stage]
        raise FileNotFoundError(
            f"{len(missing)} {kind} are missing, including {preview}"
        )
    return np.stack(features), np.array(labels), np.array(empty_rows), np.array(lengths)


def cohort_rows(splits):
    rows = []
    seen = set()
    for name in ("train", "val", "test"):
        for item in splits[name]:
            if item["id"] in seen:
                continue
            seen.add(item["id"])
            rows.append(
                {
                    "id": item["id"],
                    "label": item["label"],
                    "site": item["id"].split("/")[0],
                }
            )
    return rows


def ensure_split(processed, seed):
    """Use an existing split file, or write one with the seed-0 rule."""
    path = processed / f"data_splits_seed{seed}.json"
    if path.exists():
        return path
    base_path = processed / "data_splits_seed0.json"
    if not base_path.exists():
        raise FileNotFoundError(f"missing {base_path}; seed 0 is the cohort to re-split")
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "prepare_abide_metadata",
        Path(__file__).resolve().parent / "prepare_abide_metadata.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    base = json.loads(base_path.read_text())
    splits = module.stratified_split(cohort_rows(base), seed=seed)
    path.write_text(json.dumps(splits, indent=2) + "\n")
    print(f"wrote {path} from the seed-0 cohort")
    return path


def majority_accuracy(train_labels, labels):
    majority = np.bincount(train_labels).argmax()
    return float((labels == majority).mean())


def score_split(clf, scaler, features, labels, train_labels):
    pred = clf.predict(scaler.transform(features))
    return {
        "n": int(len(labels)),
        "accuracy": float(accuracy_score(labels, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, pred)),
        "macro_f1": float(f1_score(labels, pred, average="macro", zero_division=0)),
        "majority_accuracy": majority_accuracy(train_labels, labels),
    }


def select_penalty(features, labels):
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    chosen = None
    chosen_score = -1.0
    table = []
    for penalty in PENALTIES:
        fold_scores = []
        for train_idx, held_idx in folds.split(features, labels):
            scaler = StandardScaler()
            train_x = scaler.fit_transform(features[train_idx])
            held_x = scaler.transform(features[held_idx])
            clf = LogisticRegression(C=float(penalty), solver="liblinear", max_iter=500)
            clf.fit(train_x, labels[train_idx])
            fold_scores.append(accuracy_score(labels[held_idx], clf.predict(held_x)))
        mean_score = float(np.mean(fold_scores))
        table.append((float(penalty), mean_score))
        if mean_score > chosen_score:
            chosen = float(penalty)
            chosen_score = mean_score
    return chosen, chosen_score, table


def reading(stage, cv_acc, test_acc):
    if stage == "fmri" and cv_acc >= 0.60 and test_acc >= 0.60:
        return (
            "The correlations predict the diagnosis on held-out people, so the time series "
            "contain it and the embedding average is the step that loses it."
        )
    subject = {
        "fmri": "the correlations do",
        "t1": "the cropped T1 does",
        "fmri_embed": "the fMRI encoder tokens do",
        "t1_embed": "the T1 encoder tokens do",
        "joint": "the joined encoder tokens do",
    }[stage]
    held_out = {
        "fmri": "The correlations predict the diagnosis on held-out people.",
        "t1": "The cropped T1 predicts the diagnosis on held-out people.",
        "fmri_embed": "The fMRI encoder tokens predict the diagnosis on held-out people.",
        "t1_embed": "The T1 encoder tokens predict the diagnosis on held-out people.",
        "joint": "The joined fMRI and T1 tokens predict the diagnosis on held-out people.",
    }[stage]
    if cv_acc >= 0.60 and test_acc >= 0.60:
        return held_out
    if cv_acc >= 0.60 and test_acc < 0.60:
        return "Cross-validation on the training people is above chance and the test set stays near chance."
    if test_acc >= 0.60:
        return "The test set is above chance and the training cross-validation is not. Read that as a small-sample fluctuation."
    return (
        "Cross-validation and the test set stay near chance, so "
        f"{subject} not carry a usable diagnosis signal."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("fmri", "t1", "fmri_embed", "t1_embed", "joint"),
        default="fmri",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fmri-dir", type=Path, default=Path("data/abide_i/processed/fmri"))
    parser.add_argument("--t1-dir", type=Path, default=Path("data/abide_i/processed/t1"))
    parser.add_argument(
        "--embed-dir",
        type=Path,
        default=Path("experiments/stage0_embed/downstream_embed/AbideI"),
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/abide_i/processed"),
    )
    parser.add_argument(
        "--splits",
        type=Path,
        default=None,
        help="Split file. Default: data_splits_seed<seed>.json in --processed-dir.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional JSON file for the scores.",
    )
    args = parser.parse_args()

    splits_path = args.splits or ensure_split(args.processed_dir, args.seed)
    with splits_path.open() as handle:
        splits = json.load(handle)

    if args.stage in ("fmri_embed", "t1_embed", "joint") and not args.embed_dir.is_dir():
        raise FileNotFoundError(
            f"{args.embed_dir} is not on disk. Run stage 0 embedding before this probe."
        )

    loaded = {
        name: load_split(args.stage, splits[name], args.fmri_dir, args.t1_dir, args.embed_dir)
        for name in ("train", "val", "test")
    }
    train_x, train_y = loaded["train"][0], loaded["train"][1]
    print(f"stage: {args.stage}")
    print(f"seed: {args.seed}")
    print(f"split: {splits_path}")
    print(f"features: {train_x.shape[1]}")
    print(f"labels after converting DX_GROUP 1/2 to 0/1: {sorted(set(train_y.tolist()))}")
    print(f"train balance: class0={int((train_y == 0).sum())} class1={int((train_y == 1).sum())}")
    if args.stage == "fmri":
        empty = np.concatenate([loaded[name][2] for name in loaded])
        length = np.concatenate([loaded[name][3] for name in loaded])
        print(
            f"empty regions per subject: min={empty.min()} median={np.median(empty):.0f} max={empty.max()}"
        )
        print(
            f"time points per subject: min={length.min()} median={np.median(length):.0f} max={length.max()}"
        )
    print()

    penalty, cv_acc, table = select_penalty(train_x, train_y)
    print("penalty chosen by 5-fold accuracy inside the training split:")
    for value, score in table:
        mark = "  <-- used" if value == penalty else ""
        print(f"  C={value:.4g}  train_cv acc={score:.3f}{mark}")
    print()

    scaler = StandardScaler()
    clf = LogisticRegression(C=penalty, solver="liblinear", max_iter=500)
    clf.fit(scaler.fit_transform(train_x), train_y)
    print(f"train_cv n={len(train_y):3}  acc={cv_acc:.3f}  (this is the training number to read)")
    scored = {}
    for name in ("val", "test"):
        row = score_split(clf, scaler, loaded[name][0], loaded[name][1], train_y)
        scored[name] = row
        print(
            f"{name:8} n={row['n']:3}  "
            f"acc={row['accuracy']:.3f}  balanced={row['balanced_accuracy']:.3f}  "
            f"macro_f1={row['macro_f1']:.3f}  majority={row['majority_accuracy']:.3f}"
        )
    print()
    text = reading(args.stage, cv_acc, scored["test"]["accuracy"])
    print(text)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "stage": args.stage,
            "seed": args.seed,
            "split": str(splits_path),
            "n_features": int(train_x.shape[1]),
            "penalty": penalty,
            "train_cv_accuracy": cv_acc,
            "penalty_table": [{"C": value, "accuracy": score} for value, score in table],
            "val": scored["val"],
            "test": scored["test"],
            "reading": text,
        }
        args.out.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
