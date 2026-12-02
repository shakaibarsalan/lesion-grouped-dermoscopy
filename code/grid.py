"""Run plans for the notebook. Paths assume prepare_data.py ran with --root /content/data."""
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


def run_grid(plan, out_dir, max_hours=None):
    t0 = time.time()
    for i, p in enumerate(plan):
        if max_hours and (time.time() - t0) / 3600 > max_hours:
            print("time budget reached; stopping before", p["run_id"]); break
        r = central(out_dir=out_dir, **p)
        print("RUNJSON " + json.dumps(r, separators=(",", ":")), flush=True)
        t = r["test"]; e = r.get("ext_test", {})
        print(f"[{i + 1}/{len(plan)}] RESULT {p['run_id']} bacc={t['balanced_accuracy']:.4f} "
              f"f1={t['macro_f1']:.4f} mel={t['per_class_recall'].get('mel', float('nan')):.4f} "
              f"ext_bacc={e.get('balanced_accuracy', float('nan')):.4f} wall={r['wall_s']}s", flush=True)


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
