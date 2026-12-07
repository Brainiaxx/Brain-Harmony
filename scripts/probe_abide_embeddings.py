"""Linear probe of the stage-0 ABIDE embeddings, skipping the harmonizer.

Each file in experiments/stage0_embed/downstream_embed/AbideI is one subject.
`data` is the fMRI tokens followed by the T1 tokens. This script averages
those tokens into one vector per person and fits a logistic regression on
the training split only.

Run from the repo root, on the machine that has the embedding files:

    python scripts/probe_abide_embeddings.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

N_FMRI_TOKENS = 400 * 11
N_T1_TOKENS = 1200
N_TOKENS = N_FMRI_TOKENS + N_T1_TOKENS


def subject_path(embed_dir, subject_id):
    return embed_dir / f"{subject_id.replace('/', '~')}.npz"


def load_subject(path):
    with np.load(path) as arr:
        tokens = np.squeeze(arr["data"]).astype(np.float64)
        label = int(np.squeeze(arr["label"]))
        mask = np.squeeze(arr["attn_mask"]).astype(bool)
    if tokens.ndim != 2:
        raise ValueError(f"{path} data has shape {tokens.shape}, expected (tokens, dim)")
    if tokens.shape[0] == 400 * 18 + N_T1_TOKENS:
        raise ValueError(
            f"{path} has {tokens.shape[0]} tokens, which is the old 18-patch embedding. "
            "This probe expects the 11-patch files (5600 tokens)."
        )
    if tokens.shape[0] != N_TOKENS:
        raise ValueError(f"{path} has {tokens.shape[0]} tokens, expected {N_TOKENS}")
    if mask.shape != (N_FMRI_TOKENS,):
        raise ValueError(f"{path} attn_mask has shape {mask.shape}, expected {(N_FMRI_TOKENS,)}")
    return tokens, label, mask


def pool(tokens, mask):
    fmri = tokens[:N_FMRI_TOKENS]
    t1 = tokens[N_FMRI_TOKENS:]
    valid = fmri[mask]
    if valid.shape[0] == 0:
        raise ValueError("subject has no valid fMRI tokens")
    fmri_mean = valid.mean(axis=0)
    t1_mean = t1.mean(axis=0)
    fused = np.concatenate([valid, t1], axis=0).mean(axis=0)
    return {"fused": fused, "fmri": fmri_mean, "t1": t1_mean}


def load_split(embed_dir, samples):
    features = {"fused": [], "fmri": [], "t1": []}
    labels = []
    valid_counts = []
    missing = []
    for item in samples:
        path = subject_path(embed_dir, item["id"])
        if not path.exists():
            missing.append(item["id"])
            continue
        tokens, label, mask = load_subject(path)
        pooled = pool(tokens, mask)
        for name in features:
            features[name].append(pooled[name])
        labels.append(label)
        valid_counts.append(int(mask.sum()))
    if missing:
        preview = ", ".join(missing[:5])
        raise FileNotFoundError(
            f"{len(missing)} embeddings are missing under {embed_dir}, including {preview}"
        )
    return {name: np.stack(rows) for name, rows in features.items()}, np.array(labels), np.array(valid_counts)


def majority_accuracy(train_labels, labels):
    majority = np.bincount(train_labels).argmax()
    return float((labels == majority).mean())


def fit_and_score(train_x, train_y, sets):
    scaler = StandardScaler()
    train_x = scaler.fit_transform(train_x)
    clf = LogisticRegression(C=1e4, solver="lbfgs", max_iter=5000)
    clf.fit(train_x, train_y)
    rows = []
    for split, (features, labels) in sets.items():
        pred = clf.predict(scaler.transform(features))
        rows.append(
            {
                "split": split,
                "n": len(labels),
                "accuracy": accuracy_score(labels, pred),
                "balanced_accuracy": balanced_accuracy_score(labels, pred),
                "macro_f1": f1_score(labels, pred, average="macro", zero_division=0),
                "majority_accuracy": majority_accuracy(train_y, labels),
            }
        )
    return rows


def reading(train_acc, test_acc):
    if train_acc < 0.60:
        return "Training accuracy stays near chance, so this average does not carry the diagnosis."
    if test_acc < 0.60:
        return "The probe fits the training subjects and the test set stays near chance."
    return "The probe holds above chance on the test set, so this average carries the diagnosis."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--embed-dir",
        type=Path,
        default=Path("experiments/stage0_embed/downstream_embed/AbideI"),
    )
    parser.add_argument(
        "--splits",
        type=Path,
        default=Path("data/abide_i/processed/data_splits_seed0.json"),
    )
    args = parser.parse_args()

    with args.splits.open() as handle:
        splits = json.load(handle)

    loaded = {name: load_split(args.embed_dir, splits[name]) for name in ("train", "val", "test")}
    train_y = loaded["train"][1]
    print(f"embeddings: {args.embed_dir}")
    print(f"labels in the files are 0/1: {sorted(set(train_y.tolist()))}")
    print(
        "train balance: "
        f"class0={int((train_y == 0).sum())} class1={int((train_y == 1).sum())}"
    )
    valid = np.concatenate([loaded[name][2] for name in loaded])
    print(
        f"valid fMRI tokens per subject: min={valid.min()} median={np.median(valid):.0f} max={valid.max()} "
        f"(4400 means every time patch was real)"
    )
    print()

    for name in ("fused", "fmri", "t1"):
        train_x = loaded["train"][0][name]
        spread = train_x.std(axis=0).mean()
        print(f"=== {name} mean  dim={train_x.shape[1]}  mean feature std across train subjects={spread:.4f}")
        sets = {split: (loaded[split][0][name], loaded[split][1]) for split in loaded}
        rows = fit_and_score(train_x, train_y, sets)
        for row in rows:
            print(
                f"  {row['split']:5} n={row['n']:3}  "
                f"acc={row['accuracy']:.3f}  balanced={row['balanced_accuracy']:.3f}  "
                f"macro_f1={row['macro_f1']:.3f}  majority={row['majority_accuracy']:.3f}"
            )
        by_split = {row["split"]: row["accuracy"] for row in rows}
        print(f"  {reading(by_split['train'], by_split['test'])}")
        print()


if __name__ == "__main__":
    main()
