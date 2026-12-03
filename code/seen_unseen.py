"""Score models separately on test images whose lesion is / is not in the training set.

Central HAM10000 runs: random split (lesions shared across partitions) -> test images split into
  'seen' (lesion_id also in train) and 'unseen'. The lesion-grouped run with the same backbone, loss and seed
  is the reference (all its test lesions are unseen by construction).
Fed-ISIC2019 runs: the FLamby released fold -> same split of the test images by lesion_id.

Inputs: *_testprobs.npz (y, p, ids[, site]) anywhere under the given folders; split CSVs in splits/;
run JSONs in results/central and results/fed for the reference scores.
Output: results/seen_unseen.json
Usage: python code/seen_unseen.py .work/kaggle_out
"""
import glob, json, os, re, sys

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
HAM_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
FED_CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]


def scores(y, p, names):
    pred = p.argmax(1)
    present = [k for k in range(len(names)) if (y == k).any()]
    rec = {names[k]: float((pred[y == k] == k).mean()) for k in present}
    f1 = []
    for k in present:
        tp = float(((pred == k) & (y == k)).sum())
        prec = tp / max((pred == k).sum(), 1)
        r = rec[names[k]]
        f1.append(0.0 if prec + r == 0 else 2 * prec * r / (prec + r))
    return {"n": int(len(y)), "balanced_accuracy": float(np.mean(list(rec.values()))), "macro_f1": float(np.mean(f1)),
            "per_class_recall": rec, "class_counts": {names[k]: int((y == k).sum()) for k in present}}


def main(dirs):
    files = {}
    for d in dirs:
        for f in glob.glob(os.path.join(d, "**", "*_testprobs.npz"), recursive=True):
            files[os.path.basename(f)[:-len("_testprobs.npz")]] = f
    out = {"central": {}, "fed": {}}
    for rid, f in sorted(files.items()):
        z = np.load(f, allow_pickle=True)
        y, p, ids = z["y"], z["p"], z["ids"]
        m = re.match(r"^(effb0|vits|resnet50)_(\w+)_(random|grouped)_s(\d)$", rid)
        if m:
            b, loss, split, s = m.groups()
            if split != "random":
                continue
            sp = pd.read_csv(os.path.join(ROOT, "splits", f"ham_random_seed{s}.csv")).set_index("image_id")
            tr = set(sp[sp.split == "train"].lesion_id)
            trv = set(sp[sp.split.isin(["train", "val"])].lesion_id)
            les = sp.loc[ids, "lesion_id"].values
            seen = np.isin(les, list(tr))
            seen_tv = np.isin(les, list(trv))
            ref_f = os.path.join(ROOT, "results", "central", f"{b}_{loss}_grouped_s{s}.json")
            own_f = os.path.join(ROOT, "results", "central", f"{rid}.json")
            r = {"all": scores(y, p, HAM_CLASSES), "seen": scores(y[seen], p[seen], HAM_CLASSES),
                 "unseen": scores(y[~seen], p[~seen], HAM_CLASSES),
                 "unseen_train_val": scores(y[~seen_tv], p[~seen_tv], HAM_CLASSES),
                 "seen_frac": float(seen.mean())}
            if os.path.exists(own_f):  # check: the npz reproduces the reported score
                r["reported_all_bacc"] = json.load(open(own_f))["test"]["balanced_accuracy"]
            if os.path.exists(ref_f):
                r["grouped_ref_bacc"] = json.load(open(ref_f))["test"]["balanced_accuracy"]
            # same images for both models: test images whose lesion is unseen by the random-split model
            # and that are also in the lesion-grouped test fold (so unseen by the grouped model too)
            gk = f"{b}_{loss}_grouped_s{s}"
            if gk in files:
                zg = np.load(files[gk], allow_pickle=True)
                gpos = {k: i for i, k in enumerate(zg["ids"])}
                common = np.array([(not sn) and (k in gpos) for k, sn in zip(ids, seen)])
                gi = np.array([gpos[k] for k in ids[common]], dtype=int)
                r["common_unseen"] = {"random_model": scores(y[common], p[common], HAM_CLASSES),
                                      "grouped_model": scores(zg["y"][gi], zg["p"][gi], HAM_CLASSES)}
                gs = pd.read_csv(os.path.join(ROOT, "splits", f"ham_grouped_seed{s}.csv")).set_index("image_id")
                r["grouped_test_all_npz"] = scores(zg["y"], zg["p"], HAM_CLASSES)["balanced_accuracy"]
                r["n_lesions_train_random"] = int(len(tr))
                r["n_lesions_train_grouped"] = int(gs[gs.split == "train"].lesion_id.nunique())
            out["central"][rid] = r
            continue
        m = re.match(r"^(fed|fedlong)_(\w+?)_(released|grouped)_s(\d)$", rid)
        if m:
            kind, mode, split, s = m.groups()
            if split != "released":
                continue
            sp = pd.read_csv(os.path.join(ROOT, "splits", "fedisic_released.csv")).set_index("image")
            tr = set(sp[sp.fold == "train"].lesion_id)
            seen = np.isin(sp.loc[ids, "lesion_id"].values, list(tr))
            r = {"all": scores(y, p, FED_CLASSES), "seen": scores(y[seen], p[seen], FED_CLASSES),
                 "unseen": scores(y[~seen], p[~seen], FED_CLASSES), "seen_frac": float(seen.mean())}
            gk = f"{kind}_{mode}_grouped_s{s}"
            if gk in files:
                zg = np.load(files[gk], allow_pickle=True)
                gpos = {k: i for i, k in enumerate(zg["ids"])}
                common = np.array([(not sn) and (k in gpos) for k, sn in zip(ids, seen)])
                gi = np.array([gpos[k] for k in ids[common]], dtype=int)
                r["common_unseen"] = {"released_model": scores(y[common], p[common], FED_CLASSES),
                                      "grouped_model": scores(zg["y"][gi], zg["p"][gi], FED_CLASSES)}
            ref_f = os.path.join(ROOT, "results", "fed", f"{kind}_{mode}_grouped_s{s}.json")
            own_f = os.path.join(ROOT, "results", "fed", f"{rid}.json")
            if os.path.exists(own_f):
                r["reported_all_bacc"] = json.load(open(own_f))["test"]["pooled"]["balanced_accuracy"]
            if os.path.exists(ref_f):
                r["grouped_ref_bacc"] = json.load(open(ref_f))["test"]["pooled"]["balanced_accuracy"]
            out["fed"][rid] = r
    json.dump(out, open(os.path.join(ROOT, "results", "seen_unseen.json"), "w"), indent=1)
    for k in ("central", "fed"):
        for rid, r in out[k].items():
            print(f"{rid:32s} seen {r['seen_frac']:.3f}  all {r['all']['balanced_accuracy']:.3f} "
                  f"(rep {r.get('reported_all_bacc', float('nan')):.3f})  seen {r['seen']['balanced_accuracy']:.3f}  "
                  f"unseen {r['unseen']['balanced_accuracy']:.3f}  grouped {r.get('grouped_ref_bacc', float('nan')):.3f}"
                  + (lambda c: f"  | common n={list(c.values())[0]['n']} {list(c.values())[0]['balanced_accuracy']:.3f} vs grouped {c['grouped_model']['balanced_accuracy']:.3f}" if c else "")(r.get("common_unseen")))


if __name__ == "__main__":
    main(sys.argv[1:] or [os.path.join(ROOT, ".work", "kaggle_out")])
