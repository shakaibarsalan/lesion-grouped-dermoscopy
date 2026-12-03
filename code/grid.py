"""Run plans for Colab and Kaggle. Paths come from SB_DATA (default /content/data).

Host split (disjoint, so nothing runs twice):
  colab     : central, seed 0, EfficientNet-B0 + ViT-S, all losses, both splits (24 runs)
  kaggle_a  : central, seeds 1-2, EfficientNet-B0 + ViT-S (48 runs)
  kaggle_b  : central, ResNet-50 CE/CB-focal, seeds 0-2 (12 runs) + federated seed 0 (8 runs)
"""
import base64, glob, hashlib, io, json, os, tarfile, time

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
import skinbench as sb

DATA = os.environ.get("SB_DATA", "/content/data")
LR = {"effb0": 3e-4, "resnet50": 1e-4, "vits": 1e-4}
LOSSES = ["ce", "wce", "focal", "cbfocal", "oversample", "logitadj"]


def central(run_id, backbone, loss, split, seed, epochs=15, out_dir="/content/results/central", ext=True, workers=2, **kw):
    cfg = sb.CentralCfg(
        run_id=run_id, split_csv=f"{DATA}/splits/ham_{split}_seed{seed}.csv",
        cache_npy=f"{DATA}/ham_256.npy", ids_csv=f"{DATA}/ham_ids.csv", out_dir=out_dir,
        backbone=backbone, loss=loss, seed=seed, epochs=epochs, lr=LR[backbone],
        ext_csv=f"{DATA}/isic18_test.csv" if ext and os.path.exists(f"{DATA}/isic18_test.csv") else "",
        ext_cache_npy=f"{DATA}/isic18test_256.npy", ext_ids_csv=f"{DATA}/isic18_test_ids.csv", workers=workers, **kw)
    return sb.run_central(cfg)


def central_plan():
    """Priority order: first numbers fast, then full grids, then extra seeds and ResNet-50."""
    plan = []
    add = lambda b, l, sp, s: plan.append(dict(run_id=f"{b}_{l}_{sp}_s{s}", backbone=b, loss=l, split=sp, seed=s))
    for l in ("ce", "cbfocal"):
        for sp in ("grouped", "random"):
            add("effb0", l, sp, 0)
    for b in ("effb0", "vits"):
        for l in LOSSES:
            for sp in ("grouped", "random"):
                add(b, l, sp, 0)
    for s in (1, 2):
        for b in ("effb0", "vits"):
            for l in LOSSES:
                for sp in ("grouped", "random"):
                    add(b, l, sp, s)
    for s in (0, 1, 2):
        for l in ("ce", "cbfocal"):
            for sp in ("grouped", "random"):
                add("resnet50", l, sp, s)
    seen, out = set(), []
    for p in plan:
        if p["run_id"] not in seen:
            seen.add(p["run_id"]); out.append(p)
    return out


def plan_for(host):
    c = central_plan()
    if host == "colab":
        return [p for p in c if p["seed"] == 0 and p["backbone"] in ("effb0", "vits")]
    if host == "kaggle_a":
        # seeds 1-2, plus any seed-0 Colab runs that were not finished there (listed in SB_SKIP when done)
        skip = set(filter(None, os.environ.get("SB_SKIP", "").split(",")))
        left0 = [p for p in plan_for("colab") if p["run_id"] not in skip]
        return left0 + [p for p in c if p["seed"] in (1, 2) and p["backbone"] in ("effb0", "vits")]
    if host == "kaggle_d":  # federated seeds 1-2
        return [dict(p, kind="fed") for p in fed_plan() if p["seed"] in (1, 2)]
    if host == "kaggle_c":  # ResNet-50 re-run with torchvision weights
        return [p for p in c if p["backbone"] == "resnet50"]
    if host == "kaggle_b":
        return [p for p in c if p["backbone"] == "resnet50"] + [dict(p, kind="fed") for p in fed_plan() if p["seed"] == 0]
    if host == "kaggle_xai":  # Grad-CAM on dedicated re-trained models: 3 backbones x CE/CB-focal x 2 splits x 3 seeds
        return xai_plan()
    if host == "kaggle_fedlong":  # Fed-ISIC2019 with a 4x longer budget, test score logged every 5 rounds
        return fedlong_plan()
    raise ValueError(host)


def xai_plan():
    plan = []
    for s in (0, 1, 2):
        for b in ("vits", "effb0", "resnet50"):
            for l in ("ce", "cbfocal"):
                for sp in ("grouped", "random"):
                    plan.append(dict(run_id=f"xai_{b}_{l}_{sp}_s{s}", backbone=b, loss=l, split=sp, seed=s, xai=True))
    return plan


def fedlong_plan(rounds=80, pooled_epochs=40):
    plan = []
    add = lambda mode, split, s, r: plan.append(dict(run_id=f"fedlong_{mode}_{split}_s{s}", mode=mode, split=split,
                                                     seed=s, rounds=r, kind="fed"))
    for split in ("released", "grouped"):
        add("fedavg", split, 0, rounds)
    for split in ("released", "grouped"):
        add("pooled", split, 0, pooled_epochs)
    for split in ("released", "grouped"):
        add("fedprox", split, 0, rounds)
    for s in (1, 2):
        for split in ("released", "grouped"):
            add("fedavg", split, s, rounds)
    return plan


def run_one(p, out_dir, jsonl=None, tag=""):
    """One run (central or federated); prints RUNJSON and appends it to jsonl so partial kernels keep results."""
    p = dict(p)
    if p.pop("kind", "central") == "fed":
        r = fed(out_dir=out_dir.replace("central", "fed"), **p)
        t = r.get("test", {}).get("pooled", {})
        line = f"RESULT {tag}{p['run_id']} bacc={t.get('balanced_accuracy', float('nan')):.4f} wall={r['wall_s']}s"
    else:
        xai = p.pop("xai", None)
        if xai is None:
            xai = p["seed"] == 0 and p["loss"] in ("ce", "cbfocal") and p["backbone"] in ("effb0", "vits", "resnet50")
        r = central(out_dir=out_dir, xai_n=400 if xai else 0, mask_npy=f"{DATA}/ham_masks_256.npy" if xai else "", **p)
        t = r["test"]; e = r.get("ext_test", {})
        line = (f"RESULT {tag}{p['run_id']} bacc={t['balanced_accuracy']:.4f} f1={t['macro_f1']:.4f} "
                f"mel={t['per_class_recall'].get('mel', float('nan')):.4f} "
                f"ext_bacc={e.get('balanced_accuracy', float('nan')):.4f} wall={r['wall_s']}s")
    js = json.dumps(r, separators=(",", ":"))
    print("RUNJSON " + js, flush=True)
    if jsonl:
        with open(jsonl, "a") as f:
            f.write(js + "\n")
    print(line, flush=True)
    return r


def run_grid(plan, out_dir, max_hours=None, jsonl=None):
    t0 = time.time()
    for i, p in enumerate(plan):
        if max_hours and (time.time() - t0) / 3600 > max_hours:
            print("time budget reached; stopping before", p["run_id"]); break
        run_one(p, out_dir, jsonl, tag=f"[{i + 1}/{len(plan)}] ")


def run_claimed(plan, out_dir, claim_dir, jsonl, max_hours, wait_for=None):
    """Worker loop for several GPUs on one machine: each run is claimed with an exclusive file create."""
    t0 = time.time()
    os.makedirs(claim_dir, exist_ok=True)
    for i, p in enumerate(plan):
        if (time.time() - t0) / 3600 > max_hours:
            print("time budget reached; stopping", flush=True); break
        try:
            os.close(os.open(os.path.join(claim_dir, p["run_id"]), os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        if p.get("kind") == "fed" and wait_for:
            while not os.path.exists(wait_for):
                if (time.time() - t0) / 3600 > max_hours:
                    return
                time.sleep(30)
        try:
            run_one(p, out_dir, jsonl, tag=f"[{i + 1}/{len(plan)}] ")
        except Exception as ex:  # keep going with the next run; the error is logged
            print(f"RUNERROR {p['run_id']} {type(ex).__name__}: {ex}", flush=True)


def fed(run_id, mode, split, seed, loss="wfocal", rounds=20, out_dir="/content/results/fed", **kw):
    """Fed-ISIC2019 (FLamby centres). split: 'released' or 'grouped'. FLamby baseline: EfficientNet-B0, weighted focal."""
    csv = f"{DATA}/splits/fedisic_released.csv" if split == "released" else f"{DATA}/splits/fedisic_grouped_seed{seed}.csv"
    cfg = sb.FedCfg(run_id=run_id, split_csv=csv, cache_npy=f"{DATA}/fedisic_256.npy", ids_csv=f"{DATA}/fedisic_ids.csv",
                    out_dir=out_dir, mode=mode, loss=loss, seed=seed, rounds=rounds, workers=2, **kw)
    return sb.run_federated(cfg)


def fed_plan():
    plan = []
    for s in (0, 1, 2):
        for split in ("released", "grouped"):
            for mode in ("pooled", "fedavg", "fedprox", "local"):
                plan.append(dict(run_id=f"fed_{mode}_{split}_s{s}", mode=mode, split=split, seed=s))
    return plan


def run_fed_grid(plan, out_dir="/content/results/fed"):
    for i, p in enumerate(plan):
        r = fed(out_dir=out_dir, **p)
        print("RUNJSON " + json.dumps(r, separators=(",", ":")), flush=True)
        t = r.get("test", {}).get("pooled", {})
        print(f"[{i + 1}/{len(plan)}] RESULT {p['run_id']} bacc={t.get('balanced_accuracy', float('nan')):.4f} "
              f"wall={r['wall_s']}s", flush=True)


def export(root, chunk=4000):
    files = sorted(glob.glob(f"{root}/**/*.json", recursive=True))
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for f in files:
            tf.add(f, arcname=os.path.relpath(f, root))
    b = base64.b64encode(buf.getvalue()).decode()
    print(f"FILES {len(files)} BYTES {len(buf.getvalue())} MD5 {hashlib.md5(buf.getvalue()).hexdigest()}")
    print("===B64START===")
    for i in range(0, len(b), chunk):
        print(b[i:i + chunk])
    print("===B64END===")
