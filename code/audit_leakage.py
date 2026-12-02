"""Lesion-level leakage audit (no GPU, no images needed).

Downloads three small public metadata files and measures how many test images
share a lesion_id with a training image:
  1. FLamby Fed-ISIC2019 released split (owkin/FLamby, train_test_split)
  2. HAM10000 metadata (copy stored in the FLamby repo, from Harvard Dataverse doi:10.7910/DVN/DBW86T)
  3. ISIC 2019 training metadata (lesion_id column), from the ISIC challenge bucket
Also simulates plain random 80/20 image-level splits of HAM10000.

Usage: python audit_leakage.py --out ../results/audit/audit_leakage.json [--cache DIR]
"""
import argparse, collections, csv, json, os, random, urllib.request

URLS = {
    "flamby_split": "https://raw.githubusercontent.com/owkin/FLamby/main/flamby/datasets/fed_isic2019/dataset_creation_scripts/train_test_split",
    "ham_meta": "https://raw.githubusercontent.com/owkin/FLamby/main/flamby/datasets/fed_isic2019/HAM10000_metadata",
    "isic19_meta": "https://isic-archive.s3.amazonaws.com/challenges/2019/ISIC_2019_Training_Metadata.csv",
}
CENTERS = {"0": "BCN", "1": "HAM_vidir_molemax", "2": "HAM_vidir_modern",
           "3": "HAM_rosendahl", "4": "MSK", "5": "HAM_vienna_dias"}
CLASSES = {"0": "MEL", "1": "NV", "2": "BCC", "3": "AK", "4": "BKL", "5": "DF", "6": "VASC", "7": "SCC"}


def fetch(name, cache):
    path = os.path.join(cache, name + ".csv")
    if not os.path.exists(path):
        urllib.request.urlretrieve(URLS[name], path)
    return list(csv.DictReader(open(path)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="./_meta_cache")
    a = ap.parse_args()
    os.makedirs(a.cache, exist_ok=True)
    split, ham, m19 = fetch("flamby_split", a.cache), fetch("ham_meta", a.cache), fetch("isic19_meta", a.cache)
    out = {"sources": URLS}

    # HAM10000 structure
    per_lesion = collections.Counter(r["lesion_id"] for r in ham)
    out["ham10000"] = {
        "images": len(ham), "lesions": len(per_lesion),
        "images_per_lesion_hist": {str(k): v for k, v in sorted(collections.Counter(per_lesion.values()).items())},
        "images_in_multi_image_lesions": sum(v for v in per_lesion.values() if v > 1),
        "dx_counts": dict(collections.Counter(r["dx"] for r in ham)),
        "source_sites": {},
    }
    for site in sorted({r["dataset"] for r in ham}):
        rows = [r for r in ham if r["dataset"] == site]
        out["ham10000"]["source_sites"][site] = {
            "images": len(rows), "lesions": len({r["lesion_id"] for r in rows}),
            "dx_counts": dict(collections.Counter(r["dx"] for r in rows))}

    # Random image-level 80/20 split of HAM10000 (what many papers do)
    i2l = {r["image_id"]: r["lesion_id"] for r in ham}
    sims = []
    for seed in range(10):
        ids = list(i2l); random.Random(seed).shuffle(ids)
        test = set(ids[: round(0.2 * len(ids))])
        tr_les = {i2l[i] for i in ids if i not in test}
        leak = sum(1 for i in test if i2l[i] in tr_les)
        sims.append(leak / len(test))
    out["ham10000_random_80_20_split"] = {
        "seeds": 10, "leaky_test_fraction_mean": sum(sims) / len(sims),
        "min": min(sims), "max": max(sims)}

    # FLamby Fed-ISIC2019 released split
    l19 = {r["image"]: r["lesion_id"] for r in m19 if r["lesion_id"]}
    train_les = {l19[r["image"]] for r in split if r["fold"] == "train" and r["image"] in l19}
    test_rows = [r for r in split if r["fold"] == "test"]
    shared = {l19[r["image"]] for r in test_rows if r["image"] in l19} & train_les
    leaky = [r for r in test_rows if l19.get(r["image"]) in train_les]
    fl = {"train_images": sum(1 for r in split if r["fold"] == "train"), "test_images": len(test_rows),
          "lesion_ids_shared_train_test": len(shared),
          "train_images_with_lesion_in_test": sum(1 for r in split if r["fold"] == "train" and l19.get(r["image"]) in shared),
          "test_images_with_same_lesion_in_train": len(leaky),
          "leaky_test_fraction": len(leaky) / len(test_rows), "per_center": {}, "per_class": {}}
    for c, name in CENTERS.items():
        t = [r for r in test_rows if r["center"] == c]
        k = [r for r in t if l19.get(r["image"]) in train_les]
        fl["per_center"][name] = {"test": len(t), "leaky": len(k), "fraction": len(k) / max(1, len(t)),
                                  "train": sum(1 for r in split if r["center"] == c and r["fold"] == "train")}
    for c, name in CLASSES.items():
        t = [r for r in test_rows if r["target"] == c]
        k = [r for r in t if l19.get(r["image"]) in train_les]
        fl["per_class"][name] = {"test": len(t), "leaky": len(k), "fraction": len(k) / max(1, len(t))}
    out["flamby_fed_isic2019_released_split"] = fl
    bcn = collections.Counter(v for v in l19.values() if v.startswith("BCN"))
    out["isic2019_bcn"] = {"images_with_lesion_id": sum(bcn.values()), "lesions": len(bcn)}

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=2)
    print(json.dumps({k: v for k, v in fl.items() if k not in ("per_center", "per_class")}, indent=2))
    print("HAM random split leaky fraction:", out["ham10000_random_80_20_split"])


if __name__ == "__main__":
    main()
