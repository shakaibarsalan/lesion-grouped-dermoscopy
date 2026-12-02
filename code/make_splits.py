"""Build the train/val/test splits used in the paper (metadata only, CPU, seconds).

HAM10000 (7 classes):
  - grouped: StratifiedGroupKFold on lesion_id, stratified by dx -> 70/10/20 lesion-disjoint
  - random:  StratifiedKFold on images (the common, leaky protocol), same 70/10/20 sizes
Fed-ISIC2019 (FLamby, 6 centres, 8 classes):
  - released: FLamby's own train/test split (leaky, kept as-is)
  - grouped:  per centre, lesion-disjoint re-split with the same test fraction as FLamby

Seeds 0, 1, 2. Output: CSVs under --out (image id, label, site, lesion_id, split).

Usage: python make_splits.py --cache DIR_WITH_META --out ../splits
(the --cache dir is the one filled by audit_leakage.py)
"""
import argparse, os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

HAM_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
ISIC_CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]
CENTERS = {0: "BCN", 1: "HAM_vidir_molemax", 2: "HAM_vidir_modern", 3: "HAM_rosendahl", 4: "MSK", 5: "HAM_vienna_dias"}


def pick_fold(splitter, X, y, groups, n_folds, fold_idx):
    it = splitter.split(X, y, groups) if groups is not None else splitter.split(X, y)
    for i, (a, b) in enumerate(it):
        if i == fold_idx:
            return a, b
    raise RuntimeError


def ham_splits(meta, seed, grouped):
    """20% test (1 of 5 folds), then 1/8 of the rest as val (=10% overall)."""
    y = meta["dx"].map(HAM_CLASSES.index).values
    g = meta["lesion_id"].values
    if grouped:
        outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        tr, te = pick_fold(outer, np.zeros(len(y)), y, g, 5, 0)
        inner = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=seed)
        a, b = pick_fold(inner, np.zeros(len(tr)), y[tr], g[tr], 8, 0)
    else:
        outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        tr, te = pick_fold(outer, np.zeros(len(y)), y, None, 5, 0)
        inner = StratifiedKFold(n_splits=8, shuffle=True, random_state=seed)
        a, b = pick_fold(inner, np.zeros(len(tr)), y[tr], None, 8, 0)
    split = np.array(["train"] * len(y), dtype=object)
    split[te] = "test"
    split[tr[b]] = "val"
    out = meta[["image_id", "lesion_id", "dx", "dataset"]].copy()
    out["label"] = y
    out["split"] = split
    return out


def leak_frac(df):
    tr = set(df.loc[df.split != "test", "lesion_id"])
    te = df[df.split == "test"]
    return float(te.lesion_id.isin(tr).mean())


def fedisic_grouped(split, l19, seed):
    """Per centre: keep FLamby's test fraction, but make train/test lesion-disjoint."""
    rows = []
    for c in sorted(split.center.unique()):
        d = split[split.center == c].copy()
        d["lesion_id"] = d.image.map(l19)
        test_frac = (d.fold == "test").mean()
        k = int(round(1 / test_frac))  # FLamby uses 20% -> 5 folds
        sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        y = d.target.values
        # classes with < k groups can make the stratifier complain; that is fine (warning only)
        tr, te = pick_fold(sgkf, np.zeros(len(d)), y, d.lesion_id.values, k, 0)
        s = np.array(["train"] * len(d), dtype=object)
        s[te] = "test"
        d["fold"] = s
        rows.append(d)
    out = pd.concat(rows)
    # a few lesion IDs appear in two centres: put each such lesion wholly in the fold that holds most of its images
    mixed = out.groupby("lesion_id").fold.nunique()
    for les in mixed[mixed > 1].index:
        m = out.lesion_id == les
        out.loc[m, "fold"] = out.loc[m, "fold"].mode().iloc[0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta = pd.read_csv(os.path.join(a.cache, "ham_meta.csv"))
    report = []
    for seed in (0, 1, 2):
        for grouped in (True, False):
            df = ham_splits(meta, seed, grouped)
            name = f"ham_{'grouped' if grouped else 'random'}_seed{seed}.csv"
            df.to_csv(os.path.join(a.out, name), index=False)
            report.append((name, df.split.value_counts().to_dict(), round(leak_frac(df), 4)))

    split = pd.read_csv(os.path.join(a.cache, "flamby_split.csv"))
    m19 = pd.read_csv(os.path.join(a.cache, "isic19_meta.csv"))
    l19 = dict(zip(m19.image, m19.lesion_id))
    rel = split.copy()
    rel["lesion_id"] = rel.image.map(l19)
    rel.to_csv(os.path.join(a.out, "fedisic_released.csv"), index=False)
    tr = set(rel.loc[rel.fold == "train", "lesion_id"])
    report.append(("fedisic_released.csv", rel.fold.value_counts().to_dict(),
                   round(float(rel[rel.fold == "test"].lesion_id.isin(tr).mean()), 4)))
    for seed in (0, 1, 2):
        g = fedisic_grouped(split, l19, seed)
        name = f"fedisic_grouped_seed{seed}.csv"
        g.to_csv(os.path.join(a.out, name), index=False)
        tr = set(g.loc[g.fold == "train", "lesion_id"])
        report.append((name, g.fold.value_counts().to_dict(),
                       round(float(g[g.fold == "test"].lesion_id.isin(tr).mean()), 4)))
    with open(os.path.join(a.out, "SPLITS_REPORT.txt"), "w") as f:
        for r in report:
            line = f"{r[0]}: sizes={r[1]} leaky_test_fraction={r[2]}"
            print(line)
            f.write(line + "\n")


if __name__ == "__main__":
    main()
