"""Download HAM10000 (+ masks, + ISIC 2018 Task 3 official test set) and build 256x256 caches.
Runs on Colab/Kaggle, not on the Mac. Sources:
  images:   ISIC 2018 Task 3 training input (= the 10,015 HAM10000 images), ISIC challenge S3 bucket
  test:     ISIC 2018 Task 3 test images + ground truth (Harvard Dataverse doi:10.7910/DVN/DBW86T)
  masks:    HAM10000_segmentations_lesion_tschandl.zip (same Dataverse record; Tschandl et al. 2020)
  metadata: HAM10000 metadata with lesion_id and dataset columns (copy kept in owkin/FLamby)
Usage: python prepare_data.py --root /content/data [--skip-test] [--skip-masks]
"""
import argparse, os, subprocess, sys, zipfile
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from skinbench import find_images, prepare_cache

URLS = {
    "train_zip": "https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task3_Training_Input.zip",
    "test_zip": "https://dataverse.harvard.edu/api/access/datafile/3855824",
    "test_gt": "https://dataverse.harvard.edu/api/access/datafile/6924466?format=original",
    "masks_zip": "https://dataverse.harvard.edu/api/access/datafile/3838943",
    "ham_meta": "https://raw.githubusercontent.com/owkin/FLamby/main/flamby/datasets/fed_isic2019/HAM10000_metadata",
    "flamby_split": "https://raw.githubusercontent.com/owkin/FLamby/main/flamby/datasets/fed_isic2019/dataset_creation_scripts/train_test_split",
    "isic19_meta": "https://isic-archive.s3.amazonaws.com/challenges/2019/ISIC_2019_Training_Metadata.csv",
    "isic19_zip": "https://isic-archive.s3.amazonaws.com/challenges/2019/ISIC_2019_Training_Input.zip",
}
HAM_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def get(url, dest):
    if not os.path.exists(dest):
        subprocess.run(["wget", "-q", "-O", dest + ".part", url], check=True)
        os.replace(dest + ".part", dest)
    return dest


def unzip(z, d):
    if not os.path.exists(d):
        with zipfile.ZipFile(z) as f:
            f.extractall(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/content/data")
    ap.add_argument("--skip-test", action="store_true")
    ap.add_argument("--skip-masks", action="store_true")
    ap.add_argument("--fedisic", action="store_true", help="only build the Fed-ISIC2019 cache (9.8 GB download)")
    ap.add_argument("--ham-dir", default="", help="folder with the HAM10000 images already present (e.g. a Kaggle input)")
    ap.add_argument("--isic19-dir", default="", help="folder with the ISIC 2019 training images already present")
    a = ap.parse_args()
    R = a.root
    if a.fedisic:
        os.makedirs(f"{R}/meta", exist_ok=True)
        split = pd.read_csv(get(URLS["flamby_split"], f"{R}/meta/flamby_split.csv")).sort_values("image")
        split[["image"]].rename(columns={"image": "image_id"}).to_csv(f"{R}/fedisic_ids.csv", index=False)
        if a.isic19_dir:
            src = find_images([a.isic19_dir])
        else:
            unzip(get(URLS["isic19_zip"], f"{R}/isic19.zip"), f"{R}/isic19_img")
            src = find_images([f"{R}/isic19_img"])
        arr = prepare_cache(list(split.image), src, f"{R}/fedisic_256.npy")
        print("fed-isic cache", arr.shape)
        return
    os.makedirs(f"{R}/meta", exist_ok=True)
    for k, n in (("ham_meta", "ham_meta.csv"), ("flamby_split", "flamby_split.csv"), ("isic19_meta", "isic19_meta.csv")):
        get(URLS[k], f"{R}/meta/{n}")
    meta = pd.read_csv(f"{R}/meta/ham_meta.csv")
    meta[["image_id"]].to_csv(f"{R}/ham_ids.csv", index=False)

    if a.ham_dir:
        paths = find_images([a.ham_dir])
    else:
        unzip(get(URLS["train_zip"], f"{R}/train.zip"), f"{R}/train_img")
        paths = find_images([f"{R}/train_img"])
    arr = prepare_cache(list(meta.image_id), paths, f"{R}/ham_256.npy")
    print("train cache", arr.shape)

    if not a.skip_masks:
        unzip(get(URLS["masks_zip"], f"{R}/masks.zip"), f"{R}/masks")
        mp = {k.replace("_segmentation", ""): v for k, v in find_images([f"{R}/masks"]).items()}
        m = prepare_cache(list(meta.image_id), mp, f"{R}/ham_masks_256.npy", is_mask=True)
        print("mask cache", m.shape, "mean lesion area", float((m[:200] > 127).mean()))

    if not a.skip_test:
        unzip(get(URLS["test_zip"], f"{R}/test.zip"), f"{R}/test_img")
        gt = pd.read_csv(get(URLS["test_gt"], f"{R}/meta/isic18_test_gt.csv"), sep=None, engine="python")
        idcol = next(c for c in ("image_id", "image", "isic_id") if c in gt.columns)
        print("test GT columns:", list(gt.columns)[:10])
        cols = [c for c in gt.columns if c.upper() in ("MEL", "NV", "BCC", "AKIEC", "BKL", "DF", "VASC")]
        if cols:  # one-hot format
            name = {c: c.lower() for c in cols}
            dx = gt[cols].idxmax(axis=1).map(name)
        else:
            dx = gt["dx"]
        ext = pd.DataFrame({"image_id": gt[idcol], "label": dx.map(HAM_CLASSES.index)})
        tp = find_images([f"{R}/test_img"])
        missing = sorted(set(ext.image_id) - set(tp))
        print(f"official test: {len(ext)} labelled, {len(missing)} without an image file (dropped): {missing[:5]}")
        ext = ext[ext.image_id.isin(tp)].reset_index(drop=True)
        ext.to_csv(f"{R}/isic18_test.csv", index=False)
        ext[["image_id"]].to_csv(f"{R}/isic18_test_ids.csv", index=False)
        t = prepare_cache(list(ext.image_id), tp, f"{R}/isic18test_256.npy")
        print("official test cache", t.shape, ext.label.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    main()
