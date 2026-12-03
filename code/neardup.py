"""Near-duplicate search (GPU embeddings + perceptual hash) on the 256x256 caches.

1. Official ISIC 2018 Task 3 test images vs all HAM10000 images (the training pool of every central model).
2. HAM10000 vs HAM10000 across different lesion IDs (duplicates that lesion grouping cannot catch).
Same-lesion pairs give the reference: how similar two images of one lesion usually are.

Outputs in --out: test_vs_ham.csv, ham_pairs.csv, summary.json, montage_*.png (pairs for a visual check).
Usage: python neardup.py --data /tmp/sbdata --out /kaggle/working/neardup
"""
import argparse, json, os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def embed(arr, device, batch=256):
    import timm
    m = timm.create_model("efficientnet_b0.ra_in1k", pretrained=True, num_classes=0).to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    o = (arr.shape[1] - 224) // 2
    out = []
    with torch.no_grad():
        for s in range(0, len(arr), batch):
            x = torch.from_numpy(np.ascontiguousarray(arr[s:s + batch, o:o + 224, o:o + 224])).to(device)
            x = (x.permute(0, 3, 1, 2).float() / 255 - mean) / std
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                f = m(x)
            out.append(F.normalize(f.float(), dim=1).cpu())
    return torch.cat(out)


def phash(arr, batch=512):
    """64-bit DCT hash per image (32x32 grey, top-left 8x8 DCT block, median threshold)."""
    from scipy.fft import dctn
    bits = []
    for s in range(0, len(arr), batch):
        x = torch.from_numpy(np.ascontiguousarray(arr[s:s + batch])).permute(0, 3, 1, 2).float()
        g = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2])[:, None]
        g = F.interpolate(g, size=(32, 32), mode="area")[:, 0].numpy()
        d = dctn(g, axes=(1, 2), norm="ortho")[:, :8, :8].reshape(len(g), 64)
        med = np.median(d[:, 1:], axis=1, keepdims=True)
        bits.append(np.packbits(d > med, axis=1))
    return np.concatenate(bits)  # (N, 8) uint8


_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hamming_min(a, b, chunk=256):
    """For every row of a: min Hamming distance to rows of b and its index."""
    best_d, best_i = np.empty(len(a), int), np.empty(len(a), int)
    for s in range(0, len(a), chunk):
        x = a[s:s + chunk, None, :] ^ b[None, :, :]
        d = _POP[x].sum(2)
        best_i[s:s + chunk] = d.argmin(1)
        best_d[s:s + chunk] = d.min(1)
    return best_d, best_i


def hamming_pairs(h, i, j):
    return _POP[h[i] ^ h[j]].sum(1)


def montage(arr_a, arr_b, pairs, title_fn, path, n=48, cols=4, size=112):
    from PIL import Image, ImageDraw
    pairs = pairs[:n]
    if not len(pairs):
        return
    rows = (len(pairs) + cols - 1) // cols
    W, H = cols * (2 * size + 12), rows * (size + 18)
    img = Image.new("RGB", (W, H), "white")
    dr = ImageDraw.Draw(img)
    for k, (ia, ib) in enumerate(pairs):
        r, c = divmod(k, cols)
        x0, y0 = c * (2 * size + 12), r * (size + 18)
        for t, (src, idx) in enumerate(((arr_a, ia), (arr_b, ib))):
            im = Image.fromarray(np.asarray(src[idx])).resize((size, size))
            img.paste(im, (x0 + t * size, y0 + 16))
        dr.text((x0 + 2, y0 + 2), title_fn(k), fill="black")
    img.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ham = np.load(f"{a.data}/ham_256.npy", mmap_mode="r")
    ids = pd.read_csv(f"{a.data}/ham_ids.csv")["image_id"].values
    meta = pd.read_csv(f"{a.data}/meta/ham_meta.csv").set_index("image_id").loc[ids]
    les, dx = meta["lesion_id"].values, meta["dx"].values
    eh = embed(ham, dev)
    hh = phash(ham)
    summary = {"n_ham": int(len(ids))}

    # --- HAM vs HAM: top-k neighbours of every image
    E = eh.to(dev)
    nb_s, nb_i = [], []
    for s in range(0, len(E), 1024):
        sim = E[s:s + 1024] @ E.T
        sim[torch.arange(sim.shape[0]), torch.arange(s, s + sim.shape[0])] = -1
        v, i = sim.topk(a.k, dim=1)
        nb_s.append(v.cpu()); nb_i.append(i.cpu())
    nb_s, nb_i = torch.cat(nb_s).numpy(), torch.cat(nb_i).numpy()
    rows = []
    for i in range(len(ids)):
        for t in range(a.k):
            j = int(nb_i[i, t])
            if i < j or i not in nb_i[j]:
                rows.append((i, j, float(nb_s[i, t])))
    pr = pd.DataFrame(rows, columns=["i", "j", "cos"]).drop_duplicates(["i", "j"])
    pr["same_lesion"] = les[pr.i.values] == les[pr.j.values]
    pr["phash"] = hamming_pairs(hh, pr.i.values, pr.j.values)
    pr["id_i"], pr["id_j"] = ids[pr.i.values], ids[pr.j.values]
    pr["lesion_i"], pr["lesion_j"] = les[pr.i.values], les[pr.j.values]
    pr["dx_i"], pr["dx_j"] = dx[pr.i.values], dx[pr.j.values]
    pr.sort_values("cos", ascending=False).to_csv(f"{a.out}/ham_pairs.csv", index=False)
    # all same-lesion pairs (reference distribution), not just nearest neighbours
    g = pd.Series(np.arange(len(ids))).groupby(les)
    same = [(x, y) for _, idx in g for p_, x in enumerate(idx.values) for y in idx.values[p_ + 1:]]
    same = np.array(same)
    sc = (eh[same[:, 0]] * eh[same[:, 1]]).sum(1).numpy()
    sp = hamming_pairs(hh, same[:, 0], same[:, 1])
    q = [0.05, 0.1, 0.25, 0.5]
    summary["same_lesion_pairs"] = {"n": int(len(same)), "cos_quantiles": dict(zip(map(str, q), np.quantile(sc, q).round(4).tolist())),
                                    "phash_percentiles": {f"p{int(t * 100)}": float(np.quantile(sp, t)) for t in (0.5, 0.75, 0.9, 0.95)}}
    cross = pr[~pr.same_lesion]
    thr = {f"cos>={t}": int((cross.cos >= t).sum()) for t in (0.90, 0.93, 0.95, 0.97, 0.99)}
    thr.update({f"phash<={t}": int((cross.phash <= t).sum()) for t in (4, 8, 12)})
    summary["ham_cross_lesion_neighbour_pairs"] = thr
    summary["ham_cross_lesion_images_with_cos>=same_p10"] = int(len(set(cross[cross.cos >= np.quantile(sc, 0.1)][["i", "j"]].values.ravel())))
    top = cross.sort_values("cos", ascending=False)
    montage(ham, ham, list(zip(top.i, top.j)), lambda k: f"{top.cos.iloc[k]:.3f} ph{top.phash.iloc[k]} {top.dx_i.iloc[k]}/{top.dx_j.iloc[k]}",
            f"{a.out}/montage_ham_cross_lesion_top.png")
    rs = np.random.RandomState(0).permutation(len(same))[:48]
    montage(ham, ham, [tuple(same[r]) for r in rs], lambda k: f"same {sc[rs[k]]:.3f} ph{sp[rs[k]]}",
            f"{a.out}/montage_ham_same_lesion_sample.png")

    # --- official test vs HAM
    if os.path.exists(f"{a.data}/isic18test_256.npy"):
        te = np.load(f"{a.data}/isic18test_256.npy", mmap_mode="r")
        tid = pd.read_csv(f"{a.data}/isic18_test_ids.csv")["image_id"].values
        tl = pd.read_csv(f"{a.data}/isic18_test.csv").set_index("image_id").loc[tid]["label"].values
        et, ht = embed(te, dev), phash(te)
        sim = (et.to(dev) @ E.T)
        v, i = sim.topk(2, dim=1)
        v, i = v.cpu().numpy(), i.cpu().numpy()
        pd_, pi_ = hamming_min(ht, hh)
        df = pd.DataFrame({"image_id": tid, "label": tl, "nn_ham": ids[i[:, 0]], "nn_lesion": les[i[:, 0]],
                           "nn_dx": dx[i[:, 0]], "cos1": v[:, 0], "cos2": v[:, 1], "phash_min": pd_,
                           "phash_nn": ids[pi_]})
        df.sort_values("cos1", ascending=False).to_csv(f"{a.out}/test_vs_ham.csv", index=False)
        summary["test_vs_ham"] = {"n_test": int(len(tid)),
                                  **{f"cos>={t}": int((df.cos1 >= t).sum()) for t in (0.90, 0.93, 0.95, 0.97, 0.99)},
                                  **{f"phash<={t}": int((df.phash_min <= t).sum()) for t in (4, 8, 12)},
                                  "cos>=same_p10": int((df.cos1 >= np.quantile(sc, 0.1)).sum()),
                                  "cos>=same_p50": int((df.cos1 >= np.quantile(sc, 0.5)).sum())}
        o = np.argsort(-v[:, 0])
        montage(te, ham, [(int(k), int(i[k, 0])) for k in o], lambda k: f"{v[o[k], 0]:.3f} ph{pd_[o[k]]}",
                f"{a.out}/montage_test_vs_ham_top.png")
        po = np.argsort(pd_)
        montage(te, ham, [(int(k), int(pi_[k])) for k in po], lambda k: f"ph{pd_[po[k]]} {v[po[k], 0]:.3f}",
                f"{a.out}/montage_test_vs_ham_phash.png")
    json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=1)
    print("NEARDUP", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
