"""Build the train/val/test splits used in the paper (metadata only, CPU, seconds).

Deterministic and library-version independent: uses numpy's legacy RandomState only
(sklearn's group splitters gave different splits on different versions).

HAM10000 (7 classes):
  - grouped: per class, lesions are shuffled and whole lesions are added to test until the test
             holds ~20% of that class's images, then val ~10%; the rest is train (lesion-disjoint)
  - random:  per class, images are shuffled and cut 20/10/70 (the common, leaky protocol)
Fed-ISIC2019 (FLamby, 6 centres, 8 classes):
  - released: FLamby's own train/test split (leaky, kept as-is)
  - grouped:  per (centre, class) cell, whole lesions go to test until the cell's FLamby test share
              is reached; a lesion seen in two centres is assigned once (by its first centre)

Seeds 0, 1, 2. Output: CSVs under --out.
Usage: python make_splits.py --cache DIR_WITH_META --out ../splits
"""
import argparse, os
import numpy as np
import pandas as pd

HAM_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def grouped_assign(df, group_col, strat_col, fracs, seed):
    """fracs: list of (name, fraction) filled in order; leftover -> 'train'. Returns a Series of names."""
    rs = np.random.RandomState(seed)
    out = pd.Series("train", index=df.index, dtype=object)
    for _, d in df.groupby(strat_col, sort=True):
        sizes = d.groupby(group_col, sort=True).size()
        groups = sizes.index.values[rs.permutation(len(sizes))]
        total, pos = len(d), 0
        for name, frac in fracs:
            target, got = frac * total, 0
            while pos < len(groups) and got + sizes[groups[pos]] / 2 <= target:
                got += sizes[groups[pos]]
                out.loc[d.index[d[group_col] == groups[pos]]] = name
                pos += 1
    return out


def random_assign(df, strat_col, fracs, seed):
    rs = np.random.RandomState(seed)
    out = pd.Series("train", index=df.index, dtype=object)
    for _, d in df.groupby(strat_col, sort=True):
        idx = d.index.values[rs.permutation(len(d))]
        pos = 0
        for name, frac in fracs:
            k = int(round(frac * len(d)))
            out.loc[idx[pos:pos + k]] = name
            pos += k
    return out


def leak_frac(df, split_col="split", test="test"):
    tr = set(df.loc[df[split_col] != test, "lesion_id"])
    return float(df.loc[df[split_col] == test, "lesion_id"].isin(tr).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    report = []

    meta = pd.read_csv(os.path.join(a.cache, "ham_meta.csv")).sort_values("image_id").reset_index(drop=True)
    assert meta.groupby("lesion_id").dx.nunique().max() == 1, "a lesion with two diagnoses"
    fr = [("test", 0.2), ("val", 0.1)]
    for seed in (0, 1, 2):
        for kind in ("grouped", "random"):
            df = meta[["image_id", "lesion_id", "dx", "dataset"]].copy()
            df["label"] = df.dx.map(HAM_CLASSES.index)
            df["split"] = (grouped_assign(df, "lesion_id", "dx", fr, seed) if kind == "grouped"
                           else random_assign(df, "dx", fr, seed))
            name = f"ham_{kind}_seed{seed}.csv"
            df.to_csv(os.path.join(a.out, name), index=False)
            report.append((name, df.split.value_counts().to_dict(), round(leak_frac(df), 4)))

    split = pd.read_csv(os.path.join(a.cache, "flamby_split.csv")).sort_values("image").reset_index(drop=True)
    m19 = pd.read_csv(os.path.join(a.cache, "isic19_meta.csv"))
    split["lesion_id"] = split.image.map(dict(zip(m19.image, m19.lesion_id)))
    rel = split.copy()
    rel.to_csv(os.path.join(a.out, "fedisic_released.csv"), index=False)
    report.append(("fedisic_released.csv", rel.fold.value_counts().to_dict(), round(leak_frac(rel, "fold"), 4)))
    # one centre and one label per lesion (first by image id) so a lesion is never split across folds
    first = split.groupby("lesion_id").agg(c0=("center", "first"), t0=("target", "first"))
    for seed in (0, 1, 2):
        g = split.copy()
        g["cell"] = g.lesion_id.map(first.c0).astype(str) + "_" + g.lesion_id.map(first.t0).astype(str)
        out = pd.Series("train", index=g.index, dtype=object)
        for c, d in g.groupby("center", sort=True):
            share = (split.loc[split.center == c, "fold"] == "test").mean()
            sub = g[g.lesion_id.map(first.c0) == c]
            out.loc[sub.index] = grouped_assign(sub, "lesion_id", "cell", [("test", share)], seed + 100 * int(c))
        # images whose lesion's first centre differs from their own centre follow their lesion
        les_fold = pd.Series(out.values, index=g.lesion_id).groupby(level=0).agg(
            lambda s: "test" if (s == "test").any() else "train")
        g["fold"] = g.lesion_id.map(les_fold)
        g = g.drop(columns="cell")
        name = f"fedisic_grouped_seed{seed}.csv"
        g.to_csv(os.path.join(a.out, name), index=False)
        report.append((name, g.fold.value_counts().to_dict(), round(leak_frac(g, "fold"), 4)))

    with open(os.path.join(a.out, "SPLITS_REPORT.txt"), "w") as f:
        for r in report:
            line = f"{r[0]}: sizes={r[1]} leaky_test_fraction={r[2]}"
            print(line)
            f.write(line + "\n")


if __name__ == "__main__":
    main()
