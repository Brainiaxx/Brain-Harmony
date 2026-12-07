"""Linear probe of Schaefer-400 correlation matrices from the C-PAC time series.

Each CSV in data/abide_i/processed/fmri is one subject. This script builds
the correlation between the 400 regions, keeps the unique pairs, and fits a
logistic regression on the training split. The penalty is chosen by five-fold
cross-validation inside that split, so a perfect score on the people the
classifier has already seen is not the number to read.

Run from the repo root, on the machine that has the CSV files and the split:

    python scripts/probe_abide_embeddings.py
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


def subject_id(item):
    return item["id"].split("/")[-1].split("-")[-1]


def series_path(fmri_dir, sid):
    return fmri_dir / sid / f"{sid}_Schaefer17n400p.csv.gz"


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


def load_split(fmri_dir, samples):
    features = []
    labels = []
    empty_rows = []
    lengths = []
    missing = []
    for item in samples:
        sid = subject_id(item)
        path = series_path(fmri_dir, sid)
        if not path.exists():
            missing.append(item["id"])
            continue
        vector, empty, length = connectome(path)
        features.append(vector)
        labels.append(int(item["label"]) - 1)
        empty_rows.append(empty)
        lengths.append(length)
    if missing:
        preview = ", ".join(missing[:5])
        raise FileNotFoundError(
            f"{len(missing)} time series are missing under {fmri_dir}, including {preview}"
        )
    return np.stack(features), np.array(labels), np.array(empty_rows), np.array(lengths)


def majority_accuracy(train_labels, labels):
    majority = np.bincount(train_labels).argmax()
    return float((labels == majority).mean())


def score_split(clf, scaler, features, labels, train_labels):
    pred = clf.predict(scaler.transform(features))
    return {
        "n": len(labels),
        "accuracy": accuracy_score(labels, pred),
        "balanced_accuracy": balanced_accuracy_score(labels, pred),
        "macro_f1": f1_score(labels, pred, average="macro", zero_division=0),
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


def reading(cv_acc, test_acc):
    if cv_acc >= 0.60 and test_acc >= 0.60:
        return (
            "The correlations predict the diagnosis on held-out people, so the time series "
            "contain it and the embedding average is the step that loses it."
        )
    if cv_acc >= 0.60 and test_acc < 0.60:
        return "Cross-validation on the training people is above chance and the test set stays near chance."
    if test_acc >= 0.60:
        return "The test set is above chance and the training cross-validation is not. Read that as a small-sample fluctuation."
    return "Cross-validation and the test set stay near chance, so these correlations do not carry a usable diagnosis signal."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fmri-dir", type=Path, default=Path("data/abide_i/processed/fmri"))
    parser.add_argument(
        "--splits",
        type=Path,
        default=Path("data/abide_i/processed/data_splits_seed0.json"),
    )
    args = parser.parse_args()

    with args.splits.open() as handle:
        splits = json.load(handle)

    loaded = {name: load_split(args.fmri_dir, splits[name]) for name in ("train", "val", "test")}
    train_x, train_y = loaded["train"][0], loaded["train"][1]
    print(f"time series: {args.fmri_dir}")
    print(f"features: {train_x.shape[1]} region pairs from a {N_ROIS}x{N_ROIS} correlation matrix")
    print(f"labels after converting DX_GROUP 1/2 to 0/1: {sorted(set(train_y.tolist()))}")
    print(f"train balance: class0={int((train_y == 0).sum())} class1={int((train_y == 1).sum())}")
    empty = np.concatenate([loaded[name][2] for name in loaded])
    length = np.concatenate([loaded[name][3] for name in loaded])
    print(
        f"empty regions per subject: min={empty.min()} median={np.median(empty):.0f} max={empty.max()}"
    )
    print(f"time points per subject: min={length.min()} median={np.median(length):.0f} max={length.max()}")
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
    print(reading(cv_acc, scored["test"]["accuracy"]))


if __name__ == "__main__":
    main()
