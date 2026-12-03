"""skinbench: leakage-free skin lesion classification benchmark (central + federated + Grad-CAM checks).

Runs on a free Kaggle / Colab T4. Not meant for the Mac.

Main entry points (also used by the notebook):
  prepare_cache(...)   resize every image once to 256x256 uint8, stored in a .npy memmap
  run_central(cfg)     one central training run -> results/runs/<run_id>.json (+ test probs .npz)
  run_federated(cfg)   one FedAvg / FedProx / local / pooled run on site-defined clients
  run_xai(cfg)         Grad-CAM faithfulness numbers for a saved checkpoint

Every number in the paper must come from the JSON files these functions write.
"""
import copy, json, math, os, random, time
from dataclasses import dataclass, asdict, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
BACKBONES = {  # timm names, all ImageNet-pretrained
    "effb0": "efficientnet_b0.ra_in1k",
    "resnet50": "resnet50.tv_in1k",  # torchvision weights; a1_in1k under-fitted at lr 1e-4 (see results/excluded_resnet50_a1)
    "vits": "vit_small_patch16_224.augreg_in21k_ft_in1k",
}


# ----------------------------------------------------------------------------- data
def find_images(roots, exts=(".jpg", ".jpeg", ".png")):
    out = {}
    for root in roots:
        for d, _, fs in os.walk(root):
            for f in fs:
                if f.lower().endswith(exts):
                    out[os.path.splitext(f)[0]] = os.path.join(d, f)
    return out


def _load_square(path, size, is_mask=False):
    from PIL import Image
    im = Image.open(path).convert("L" if is_mask else "RGB")
    w, h = im.size
    s = size / min(w, h)
    im = im.resize((max(size, round(w * s)), max(size, round(h * s))),
                   Image.NEAREST if is_mask else Image.BICUBIC)
    w, h = im.size
    l, t = (w - size) // 2, (h - size) // 2
    return np.asarray(im.crop((l, t, l + size, t + size)))


def prepare_cache(ids, path_map, out_npy, size=256, is_mask=False, workers=4):
    """Resize (short side) + centre crop every image once. Returns a read-only memmap."""
    shape = (len(ids), size, size) if is_mask else (len(ids), size, size, 3)
    if os.path.exists(out_npy):
        return np.load(out_npy, mmap_mode="r")
    from concurrent.futures import ThreadPoolExecutor
    arr = np.lib.format.open_memmap(out_npy + ".tmp.npy", mode="w+", dtype=np.uint8, shape=shape)
    missing = [i for i in ids if i not in path_map]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images not found, e.g. {missing[:3]}")

    def job(k):
        arr[k] = _load_square(path_map[ids[k]], size, is_mask)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(job, range(len(ids))))
    arr.flush()
    del arr
    os.replace(out_npy + ".tmp.npy", out_npy)
    return np.load(out_npy, mmap_mode="r")


class ArrayDS(Dataset):
    def __init__(self, arr, idx, labels):
        self.arr, self.idx, self.labels = arr, np.asarray(idx), np.asarray(labels)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        x = torch.from_numpy(np.ascontiguousarray(self.arr[self.idx[i]])).permute(2, 0, 1)  # uint8 CHW
        return x, int(self.labels[i])


def gpu_augment(x, train, crop=224):
    """x: uint8 (B,3,256,256) on GPU -> normalised float (B,3,crop,crop)."""
    x = x.float() / 255.0
    B, _, H, W = x.shape
    if train:
        out = torch.empty(B, 3, crop, crop, device=x.device)
        for b in range(B):
            s = random.uniform(0.75, 1.0)
            ch, cw = int(H * s), int(W * s)
            t, l = random.randint(0, H - ch), random.randint(0, W - cw)
            p = x[b:b + 1, :, t:t + ch, l:l + cw]
            p = F.interpolate(p, size=(crop, crop), mode="bilinear", align_corners=False)
            if random.random() < 0.5:
                p = p.flip(3)
            if random.random() < 0.5:
                p = p.flip(2)
            p = torch.rot90(p, random.randint(0, 3), (2, 3))
            # mild colour jitter (brightness / contrast / saturation)
            p = p * random.uniform(0.9, 1.1)
            m = p.mean()
            p = (p - m) * random.uniform(0.9, 1.1) + m
            g = p.mean(1, keepdim=True)
            p = (p - g) * random.uniform(0.9, 1.1) + g
            out[b] = p[0].clamp(0, 1)
        x = out
    else:
        o = (H - crop) // 2
        x = x[:, :, o:o + crop, o:o + crop]
    return (x - MEAN.to(x.device)) / STD.to(x.device)


# ----------------------------------------------------------------------------- losses
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma, self.weight = gamma, weight

    def forward(self, logits, y):
        logp = F.log_softmax(logits.float(), 1)
        logpt = logp.gather(1, y[:, None]).squeeze(1)
        loss = -((1 - logpt.exp()) ** self.gamma) * logpt
        if self.weight is not None:
            loss = loss * self.weight.to(logits.device)[y]
        return loss.mean()


class WeightedCE(nn.Module):
    """Class-weighted cross-entropy computed in fp32 (the logits come out of autocast as fp16)."""
    def __init__(self, weight):
        super().__init__()
        self.register_buffer("weight", weight)

    def forward(self, logits, y):
        return F.cross_entropy(logits.float(), y, weight=self.weight.to(logits.device))


class LogitAdjustLoss(nn.Module):
    """Menon et al. 2021 logit adjustment (tau=1)."""
    def __init__(self, prior, tau=1.0):
        super().__init__()
        self.register_buffer("adj", tau * torch.log(torch.as_tensor(prior, dtype=torch.float)))

    def forward(self, logits, y):
        return F.cross_entropy(logits.float() + self.adj.to(logits.device), y)


def make_loss(name, counts, beta=0.9999):
    counts = np.asarray(counts, dtype=float)
    K = len(counts)
    inv = counts.sum() / (K * counts)
    eff = (1.0 - np.power(beta, counts)) / (1.0 - beta)
    cb = (1.0 / eff) / (1.0 / eff).sum() * K
    t = lambda a: torch.tensor(a, dtype=torch.float)
    if name in ("ce", "oversample"):
        return nn.CrossEntropyLoss()
    if name == "wce":
        return WeightedCE(t(inv))
    if name == "focal":
        return FocalLoss(2.0)
    if name == "cbfocal":
        return FocalLoss(2.0, weight=t(cb))
    if name == "wfocal":  # FLamby's baseline loss family
        return FocalLoss(2.0, weight=t(inv))
    if name == "logitadj":
        return LogitAdjustLoss(counts / counts.sum())
    raise ValueError(name)


# ----------------------------------------------------------------------------- metrics
def compute_metrics(y, prob, class_names):
    from sklearn.metrics import (balanced_accuracy_score, confusion_matrix, f1_score,
                                 recall_score, roc_auc_score, accuracy_score)
    pred = prob.argmax(1)
    K = len(class_names)
    rec = recall_score(y, pred, labels=list(range(K)), average=None, zero_division=0)
    present = [k for k in range(K) if (y == k).any() and (y != k).any()]
    aucs = {}
    for k in present:
        aucs[class_names[k]] = float(roc_auc_score((y == k).astype(int), prob[:, k]))
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=list(range(K)), average="macro", zero_division=0)),
        "per_class_recall": {class_names[k]: float(rec[k]) for k in range(K)},
        "per_class_auc": aucs,
        "macro_auc": float(np.mean(list(aucs.values()))) if aucs else float("nan"),
        "confusion": confusion_matrix(y, pred, labels=list(range(K))).tolist(),
    }


# ----------------------------------------------------------------------------- model / train
def make_model(backbone, n_classes, pretrained=True):
    import timm
    return timm.create_model(BACKBONES.get(backbone, backbone), pretrained=pretrained, num_classes=n_classes)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ps, ys = [], []
    for x, y in loader:
        x = gpu_augment(x.to(device, non_blocking=True), train=False)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            ps.append(torch.softmax(model(x).float(), 1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def train_epochs(model, loader, loss_fn, device, epochs, lr, wd, prox_ref=None, mu=0.0, steps_per_epoch=None,
                 sched_total=None, sched_offset=0, opt=None, scaler=None, const_lr=False):
    """Generic loop used by central and federated code. Warm-up + cosine LR over sched_total steps.
    Pass opt/scaler to keep optimizer state across calls (central training); FL creates fresh ones per round."""
    if opt is None:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    if scaler is None:
        scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    n_steps = steps_per_epoch or len(loader)
    total = sched_total or epochs * n_steps
    step = sched_offset
    loss_fn = loss_fn.to(device)
    model.train()
    for ep in range(epochs):
        it = iter(loader)
        for _ in range(n_steps):
            try:
                x, y = next(it)
            except StopIteration:
                it = iter(loader)
                x, y = next(it)
            x = gpu_augment(x.to(device, non_blocking=True), train=True)
            y = y.to(device, non_blocking=True)
            warm = max(1, int(0.03 * total))
            if const_lr:  # federated rounds: the round-level schedule is set by the caller
                f = 1.0
            else:
                f = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for g in opt.param_groups:
                g["lr"] = lr * f
            with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                out = model(x)
            loss = loss_fn(out, y)
            if prox_ref is not None and mu > 0:
                loss = loss + (mu / 2) * sum(((p - q) ** 2).sum() for p, q in zip(model.parameters(), prox_ref))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            step += 1
    return step


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


@dataclass
class CentralCfg:
    run_id: str
    split_csv: str            # from make_splits.py
    cache_npy: str            # prepare_cache output, rows aligned with ids_csv
    ids_csv: str              # one column 'image_id' giving the cache row order
    out_dir: str
    backbone: str = "effb0"
    loss: str = "ce"
    seed: int = 0
    epochs: int = 15
    batch: int = 64
    lr: float = 3e-4
    wd: float = 0.05
    label_col: str = "label"
    id_col: str = "image_id"
    split_col: str = "split"
    class_names: list = field(default_factory=lambda: ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"])
    save_ckpt: bool = False
    workers: int = 4
    xai_n: int = 0            # >0: Grad-CAM faithfulness on this many test images (needs mask_npy for the mask score)
    mask_npy: str = ""
    ext_csv: str = ""         # optional official test set: columns image_id,label (cache rows in ext_ids_csv order)
    ext_cache_npy: str = ""
    ext_ids_csv: str = ""


def run_central(cfg: CentralCfg):
    os.makedirs(cfg.out_dir, exist_ok=True)
    out_json = os.path.join(cfg.out_dir, cfg.run_id + ".json")
    if os.path.exists(out_json):
        print("skip (done):", cfg.run_id)
        return json.load(open(out_json))
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(cfg.split_csv)
    order = {k: i for i, k in enumerate(pd.read_csv(cfg.ids_csv)["image_id"])}
    arr = np.load(cfg.cache_npy, mmap_mode="r")
    parts = {s: df[df[cfg.split_col] == s] for s in ("train", "val", "test")}
    K = len(cfg.class_names)
    counts = np.bincount(parts["train"][cfg.label_col], minlength=K)
    mk = lambda d: ArrayDS(arr, d[cfg.id_col].map(order).values, d[cfg.label_col].values)
    tr_ds = mk(parts["train"])
    if cfg.loss == "oversample":
        w = 1.0 / counts[parts["train"][cfg.label_col].values]
        sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(w), replacement=True)
        tr = DataLoader(tr_ds, cfg.batch, sampler=sampler, num_workers=cfg.workers, pin_memory=True, drop_last=True)
    else:
        tr = DataLoader(tr_ds, cfg.batch, shuffle=True, num_workers=cfg.workers, pin_memory=True, drop_last=True)
    va = DataLoader(mk(parts["val"]), 128, num_workers=cfg.workers, pin_memory=True)
    te = DataLoader(mk(parts["test"]), 128, num_workers=cfg.workers, pin_memory=True)
    model = make_model(cfg.backbone, K).to(device)
    loss_fn = make_loss(cfg.loss, counts)
    best, best_state, hist = -1, None, []
    total = cfg.epochs * len(tr)
    opt_step = 0
    t0 = time.time()
    # one epoch at a time so we can pick the best epoch on validation balanced accuracy
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    for ep in range(cfg.epochs):
        opt_step = train_epochs(model, tr, loss_fn, device, 1, cfg.lr, cfg.wd, sched_total=total, sched_offset=opt_step,
                                opt=opt, scaler=scaler)
        yv, pv = predict(model, va, device)
        m = compute_metrics(yv, pv, cfg.class_names)
        hist.append({"epoch": ep + 1, "val_bacc": m["balanced_accuracy"], "val_macro_f1": m["macro_f1"],
                     "time_s": round(time.time() - t0, 1)})
        print(cfg.run_id, hist[-1])
        if m["balanced_accuracy"] > best:
            best = m["balanced_accuracy"]
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    model.load_state_dict(best_state)
    yt, pt = predict(model, te, device)
    res = {"config": asdict(cfg), "history": hist,
           "best_epoch": int(np.argmax([h["val_bacc"] for h in hist]) + 1),
           "test": compute_metrics(yt, pt, cfg.class_names),
           "train_counts": counts.tolist(), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
           "wall_s": round(time.time() - t0, 1)}
    np.savez_compressed(os.path.join(cfg.out_dir, cfg.run_id + "_testprobs.npz"),
                        y=yt, p=pt, ids=parts["test"][cfg.id_col].values)
    if cfg.ext_csv:
        ext = pd.read_csv(cfg.ext_csv)
        eorder = {k: i for i, k in enumerate(pd.read_csv(cfg.ext_ids_csv)["image_id"])}
        earr = np.load(cfg.ext_cache_npy, mmap_mode="r")
        el = DataLoader(ArrayDS(earr, ext["image_id"].map(eorder).values, ext["label"].values), 128,
                        num_workers=cfg.workers, pin_memory=True)
        ye, pe = predict(model, el, device)
        res["ext_test"] = compute_metrics(ye, pe, cfg.class_names)
        np.savez_compressed(os.path.join(cfg.out_dir, cfg.run_id + "_extprobs.npz"), y=ye, p=pe)
    if cfg.xai_n > 0:
        tx = time.time()
        masks = np.load(cfg.mask_npy, mmap_mode="r") if cfg.mask_npy else None
        te_rows = parts["test"][cfg.id_col].map(order).values
        df_x = run_xai(model, cfg.backbone, arr, te_rows, parts["test"][cfg.label_col].values, masks, device,
                       n_max=cfg.xai_n, seed=cfg.seed)
        rho_m, rho_s = cam_randomisation_check(lambda: model, lambda: make_model(cfg.backbone, K, pretrained=False),
                                               cfg.backbone, arr, te_rows, device, n=100, seed=cfg.seed)
        cor = df_x.pred == df_x.label
        res["xai"] = {
            "n": int(len(df_x)),
            "deletion_auc_cam": float(df_x.del_cam.mean()), "deletion_auc_random": float(df_x.del_rand.mean()),
            "insertion_auc_cam": float(df_x.ins_cam.mean()), "insertion_auc_random": float(df_x.ins_rand.mean()),
            "frac_images_cam_beats_random_deletion": float((df_x.del_cam < df_x.del_rand).mean()),
            "frac_images_cam_beats_random_insertion": float((df_x.ins_cam > df_x.ins_rand).mean()),
            "deletion_auc_random_smooth": float(df_x.del_rand_smooth.mean()),
            "insertion_auc_random_smooth": float(df_x.ins_rand_smooth.mean()),
            "frac_images_cam_beats_smooth_deletion": float((df_x.del_cam < df_x.del_rand_smooth).mean()),
            "frac_images_cam_beats_smooth_insertion": float((df_x.ins_cam > df_x.ins_rand_smooth).mean()),
            "deletion_auc_random_s14": float(df_x.del_rand_s14.mean()),
            "insertion_auc_random_s14": float(df_x.ins_rand_s14.mean()),
            "frac_images_cam_beats_s14_deletion": float((df_x.del_cam < df_x.del_rand_s14).mean()),
            "frac_images_cam_beats_s14_insertion": float((df_x.ins_cam > df_x.ins_rand_s14).mean()),
            "cam_in_mask_mean": float(df_x.cam_in_mask.mean()), "mask_area_mean": float(df_x.mask_area.mean()),
            "cam_in_mask_correct": float(df_x.cam_in_mask[cor].mean()), "cam_in_mask_wrong": float(df_x.cam_in_mask[~cor].mean()),
            "randomisation_spearman_mean": rho_m, "randomisation_spearman_std": rho_s,
            "time_s": round(time.time() - tx, 1)}
        df_x.to_csv(os.path.join(cfg.out_dir, cfg.run_id + "_xai.csv"), index=False)
        print(cfg.run_id, "XAI", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res["xai"].items()})
    if cfg.save_ckpt:
        torch.save(best_state, os.path.join(cfg.out_dir, cfg.run_id + ".pt"))
    json.dump(res, open(out_json, "w"), indent=1)
    print(cfg.run_id, "TEST bacc", round(res["test"]["balanced_accuracy"], 4),
          "EXT bacc", round(res.get("ext_test", {}).get("balanced_accuracy", float("nan")), 4),
          "mel recall", round(res["test"]["per_class_recall"].get("mel", res["test"]["per_class_recall"].get("MEL", -1)), 4))
    return res


# ----------------------------------------------------------------------------- federated
@dataclass
class FedCfg:
    run_id: str
    split_csv: str            # fedisic_*.csv or ham_*.csv (needs a site column)
    cache_npy: str
    ids_csv: str
    out_dir: str
    mode: str = "fedavg"      # fedavg | fedprox | local | pooled
    backbone: str = "effb0"
    loss: str = "wfocal"
    seed: int = 0
    rounds: int = 20          # pooled/local: number of epochs; fed: communication rounds
    local_epochs: int = 1
    mu: float = 0.01          # FedProx
    batch: int = 64
    lr: float = 5e-4
    wd: float = 1e-4
    site_col: str = "center"
    label_col: str = "target"
    id_col: str = "image"
    split_col: str = "fold"
    test_name: str = "test"
    class_names: list = field(default_factory=lambda: ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"])
    workers: int = 4


def _avg_states(states, weights):
    w = np.asarray(weights, dtype=float) / np.sum(weights)
    out = {}
    for k in states[0]:
        if states[0][k].dtype.is_floating_point:
            out[k] = sum(float(wi) * s[k].float() for wi, s in zip(w, states)).to(states[0][k].dtype)
        else:  # e.g. BN num_batches_tracked
            out[k] = states[0][k]
    return out


def run_federated(cfg: FedCfg):
    """Train with site-defined clients; report pooled test metrics and per-site test metrics.
    No validation-based early stopping here (as in FLamby): the final model is evaluated."""
    os.makedirs(cfg.out_dir, exist_ok=True)
    out_json = os.path.join(cfg.out_dir, cfg.run_id + ".json")
    if os.path.exists(out_json):
        print("skip (done):", cfg.run_id)
        return json.load(open(out_json))
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(cfg.split_csv)
    order = {k: i for i, k in enumerate(pd.read_csv(cfg.ids_csv)["image_id"])}
    arr = np.load(cfg.cache_npy, mmap_mode="r")
    K = len(cfg.class_names)
    train = df[df[cfg.split_col] != cfg.test_name]
    test = df[df[cfg.split_col] == cfg.test_name]
    sites = sorted(df[cfg.site_col].unique())
    mk = lambda d: ArrayDS(arr, d[cfg.id_col].map(order).values, d[cfg.label_col].values)
    counts_all = np.bincount(train[cfg.label_col], minlength=K)
    te_loader = DataLoader(mk(test), 128, num_workers=cfg.workers, pin_memory=True)
    t0 = time.time()

    def site_loader(s):
        d = train[train[cfg.site_col] == s]
        return DataLoader(mk(d), cfg.batch, shuffle=True, num_workers=cfg.workers, pin_memory=True,
                          drop_last=len(d) > cfg.batch)

    def eval_model(model):
        y, p = predict(model, te_loader, device)
        res = {"pooled": compute_metrics(y, p, cfg.class_names), "per_site": {}}
        site_of = test[cfg.site_col].values
        for s in sites:
            m = site_of == s
            if m.sum() > 0:
                res["per_site"][str(s)] = compute_metrics(y[m], p[m], cfg.class_names)
        return res, y, p

    results = {"config": asdict(cfg), "sites": [str(s) for s in sites],
               "train_per_site": {str(s): int((train[cfg.site_col] == s).sum()) for s in sites}}
    if cfg.mode == "pooled":
        model = make_model(cfg.backbone, K).to(device)
        tr = DataLoader(mk(train), cfg.batch, shuffle=True, num_workers=cfg.workers, pin_memory=True, drop_last=True)
        train_epochs(model, tr, make_loss(cfg.loss, counts_all), device, cfg.rounds, cfg.lr, cfg.wd)
        results["test"], y, p = eval_model(model)
    elif cfg.mode == "local":
        results["local"] = {}
        for s in sites:
            set_seed(cfg.seed)
            model = make_model(cfg.backbone, K).to(device)
            d = train[train[cfg.site_col] == s]
            c = np.bincount(d[cfg.label_col], minlength=K)
            c = np.maximum(c, 1)
            train_epochs(model, site_loader(s), make_loss(cfg.loss, c), device, cfg.rounds, cfg.lr, cfg.wd)
            results["local"][str(s)], _, _ = eval_model(model)
            print(cfg.run_id, "local", s, round(results["local"][str(s)]["pooled"]["balanced_accuracy"], 4))
        y = p = None
    else:
        glob = make_model(cfg.backbone, K).to(device)
        loaders = {s: site_loader(s) for s in sites}
        n_site = {s: int((train[cfg.site_col] == s).sum()) for s in sites}
        # every client uses the global class counts for its loss weights (no extra data leaves the site
        # beyond label histograms; stated in the paper)
        loss_fn = make_loss(cfg.loss, counts_all)
        # same number of local steps for every client per round (FLamby style): mean local epoch size
        steps = max(1, int(np.mean([math.ceil(n / cfg.batch) for n in n_site.values()]) * cfg.local_epochs))
        hist = []
        for r in range(cfg.rounds):
            states, weights = [], []
            ref = [p.detach().clone() for p in glob.parameters()] if cfg.mode == "fedprox" else None
            for s in sites:
                local = copy.deepcopy(glob)
                lr_r = cfg.lr * 0.5 * (1 + math.cos(math.pi * r / cfg.rounds))
                train_epochs(local, loaders[s], loss_fn, device, 1, lr_r, cfg.wd, prox_ref=ref,
                             mu=cfg.mu if cfg.mode == "fedprox" else 0.0, steps_per_epoch=steps,
                             const_lr=True)  # constant lr inside a round, cosine across rounds
                states.append({k: v.detach() for k, v in local.state_dict().items()})
                weights.append(n_site[s])
                del local
            glob.load_state_dict(_avg_states(states, weights))
            if (r + 1) % 5 == 0 or r + 1 == cfg.rounds:
                m, _, _ = eval_model(glob)
                hist.append({"round": r + 1, "test_bacc": m["pooled"]["balanced_accuracy"],
                             "time_s": round(time.time() - t0, 1)})
                print(cfg.run_id, hist[-1])
        results["history"] = hist
        results["local_steps_per_round"] = steps
        results["test"], y, p = eval_model(glob)
    results["wall_s"] = round(time.time() - t0, 1)
    results["gpu"] = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    if y is not None:
        np.savez_compressed(os.path.join(cfg.out_dir, cfg.run_id + "_testprobs.npz"), y=y, p=p,
                            ids=test[cfg.id_col].values, site=test[cfg.site_col].values)
    json.dump(results, open(out_json, "w"), indent=1)
    return results


# ----------------------------------------------------------------------------- Grad-CAM + faithfulness
class GradCAM:
    def __init__(self, model, backbone):
        self.model, self.acts, self.grads = model, None, None
        if backbone.startswith("vit") or "vit" in BACKBONES.get(backbone, ""):
            layer = model.blocks[-1].norm1
            self.reshape = lambda t: t[:, model.num_prefix_tokens:, :].reshape(
                t.shape[0], int(math.sqrt(t.shape[1] - model.num_prefix_tokens)), -1, t.shape[2]).permute(0, 3, 1, 2)
        elif "efficientnet" in BACKBONES.get(backbone, backbone):
            layer, self.reshape = model.conv_head, (lambda t: t)
        else:  # resnet
            layer, self.reshape = model.layer4, (lambda t: t)
        layer.register_forward_hook(lambda m, i, o: setattr(self, "acts", o))
        layer.register_full_backward_hook(lambda m, gi, go: setattr(self, "grads", go[0]))

    def __call__(self, x, cls):
        self.model.zero_grad(set_to_none=True)
        out = self.model(x)
        out.gather(1, cls[:, None]).sum().backward()
        a, g = self.reshape(self.acts), self.reshape(self.grads)
        cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        mn, mx = cam.flatten(1).min(1)[0], cam.flatten(1).max(1)[0]
        return ((cam - mn[:, None, None]) / (mx - mn + 1e-8)[:, None, None]).detach()


@torch.no_grad()
def _deletion_insertion(model, x, cls, cam, steps=20, blur_k=31):
    """Deletion: remove most-salient pixels first (replace with blurred image), track p(cls).
    Insertion: start from the blurred image and add most-salient pixels first. Returns AUCs per image."""
    import torchvision.transforms.functional as TF
    B, _, H, W = x.shape
    blurred = TF.gaussian_blur(x, kernel_size=blur_k, sigma=blur_k / 3)
    order = cam.flatten(1).argsort(1, descending=True)
    n = H * W
    dele, ins = [], []
    for k in range(steps + 1):
        m = torch.zeros(B, n, device=x.device)
        upto = int(n * k / steps)
        if upto > 0:
            m.scatter_(1, order[:, :upto], 1.0)
        m = m.view(B, 1, H, W)
        xd = x * (1 - m) + blurred * m
        xi = blurred * (1 - m) + x * m
        for xx, store in ((xd, dele), (xi, ins)):
            p = torch.softmax(model(xx).float(), 1).gather(1, cls[:, None])[:, 0]
            store.append(p)
    d, i = torch.stack(dele, 1), torch.stack(ins, 1)
    auc = lambda t: ((t[:, 1:] + t[:, :-1]) / 2).mean(1)
    return auc(d), auc(i)


def run_xai(model, backbone, arr, idx, labels, masks, device, n_max=600, batch=16, seed=0):
    """Faithfulness numbers for Grad-CAM on test images (predicted class).
    masks: uint8 memmap aligned with arr (255 = lesion) or None."""
    g = torch.Generator().manual_seed(seed)
    sel = torch.randperm(len(idx), generator=g)[:n_max].numpy()
    model.eval()
    cam_fn = GradCAM(model, backbone)
    rows = []
    for s in range(0, len(sel), batch):
        b = sel[s:s + batch]
        xb = torch.from_numpy(np.stack([arr[idx[j]] for j in b])).permute(0, 3, 1, 2).to(device)
        x = gpu_augment(xb, train=False)
        with torch.no_grad():
            pred = model(x).argmax(1)
        x.requires_grad_(False)
        with torch.enable_grad():
            cam = cam_fn(x, pred)
        # two random baselines: per-pixel noise (scattered) and smooth noise with Grad-CAM's own 7x7 resolution
        rnd = torch.rand_like(cam)
        rnd_s = F.interpolate(torch.rand(cam.shape[0], 1, 7, 7, device=cam.device), size=cam.shape[-2:],
                              mode="bilinear", align_corners=False)[:, 0]
        # third baseline: smooth noise on a 14x14 grid, the token grid of ViT-S/16 at 224 px
        rnd_s14 = F.interpolate(torch.rand(cam.shape[0], 1, 14, 14, device=cam.device), size=cam.shape[-2:],
                                mode="bilinear", align_corners=False)[:, 0]
        d_cam, i_cam = _deletion_insertion(model, x, pred, cam)
        d_rnd, i_rnd = _deletion_insertion(model, x, pred, rnd)
        d_rs, i_rs = _deletion_insertion(model, x, pred, rnd_s)
        d_rs14, i_rs14 = _deletion_insertion(model, x, pred, rnd_s14)
        inside = [float("nan")] * len(b)
        if masks is not None:
            o = (arr.shape[1] - 224) // 2
            mk = torch.from_numpy(np.stack([masks[idx[j]] for j in b]))[:, o:o + 224, o:o + 224].to(device) > 127
            inside = ((cam * mk).flatten(1).sum(1) / (cam.flatten(1).sum(1) + 1e-8)).tolist()
            area = mk.flatten(1).float().mean(1).tolist()
        else:
            area = [float("nan")] * len(b)
        for j in range(len(b)):
            rows.append({"row": int(b[j]), "label": int(labels[b[j]]), "pred": int(pred[j]),
                         "del_cam": float(d_cam[j]), "del_rand": float(d_rnd[j]), "del_rand_smooth": float(d_rs[j]),
                         "ins_cam": float(i_cam[j]), "ins_rand": float(i_rnd[j]), "ins_rand_smooth": float(i_rs[j]),
                         "del_rand_s14": float(d_rs14[j]), "ins_rand_s14": float(i_rs14[j]),
                         "cam_in_mask": inside[j], "mask_area": area[j]})
    return pd.DataFrame(rows)


def cam_randomisation_check(model_fn_trained, model_fn_random, backbone, arr, idx, device, n=100, seed=0):
    """Adebayo et al. 2018 sanity check: Spearman rank correlation between Grad-CAM of the trained model
    and of the same architecture with random weights. High correlation = the map ignores the weights."""
    from scipy.stats import spearmanr
    g = torch.Generator().manual_seed(seed)
    sel = torch.randperm(len(idx), generator=g)[:n].numpy()
    mt, mr = model_fn_trained().to(device).eval(), model_fn_random().to(device).eval()
    ct, cr = GradCAM(mt, backbone), GradCAM(mr, backbone)
    rhos = []
    for j in sel:
        x = gpu_augment(torch.from_numpy(np.ascontiguousarray(arr[idx[j]]))[None].permute(0, 3, 1, 2).to(device), False)
        with torch.no_grad():
            c = mt(x).argmax(1)
        a = ct(x, c)[0].flatten().cpu().numpy()
        b = cr(x, c)[0].flatten().cpu().numpy()
        rhos.append(spearmanr(a[::7], b[::7]).correlation)
    return float(np.nanmean(rhos)), float(np.nanstd(rhos))
