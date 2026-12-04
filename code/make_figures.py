"""Figures for the paper, built only from results/central/*.json.
Usage: python make_figures.py --results ../results --out ../paper/figures

fig_inflation.pdf: balanced accuracy, random vs lesion-grouped split, on the internal test partition
(left) and the official ISIC 2018 test set (right), one row per backbone, one line per imbalance method.
Mean over available seeds, error bars = sample std when n > 1.
"""
import argparse, glob, json, os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERIES = {"random": "#2a78d6", "grouped": "#eb6834"}          # validated categorical slots 1-2 (light)
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
LOSS_ORDER = ["ce", "wce", "focal", "cbfocal", "oversample", "logitadj"]
LOSS_NAME = {"ce": "CE", "wce": "Weighted CE", "focal": "Focal", "cbfocal": "CB focal",
             "oversample": "Oversampling", "logitadj": "Logit adj."}
BB_NAME = {"effb0": "EfficientNet-B0", "resnet50": "ResNet-50", "vits": "ViT-S/16"}


def load(results):
    d = defaultdict(lambda: defaultdict(list))
    for p in glob.glob(os.path.join(results, "central", "*.json")):
        r = json.load(open(p))
        c = r["config"]
        sp = "grouped" if "grouped" in c["split_csv"] else "random"
        d[(c["backbone"], c["loss"], sp)]["int"].append(r["test"]["balanced_accuracy"])
        if "ext_test" in r:
            d[(c["backbone"], c["loss"], sp)]["ext"].append(r["ext_test"]["balanced_accuracy"])
    return d


def fig_fedlong(results, out_dir):
    """Test balanced accuracy vs round for the 80-round FedAvg runs (mean over seeds, band = min-max),
    with the 20-round runs of the main table as hollow markers at round 20."""
    runs = defaultdict(list)
    for p in glob.glob(os.path.join(results, "fedlong", "fedlong_fedavg_*.json")):
        r = json.load(open(p))
        sp = "released" if "released" in r["config"]["split_csv"] else "grouped"
        runs[sp].append(r["history"])
    if not runs:
        return
    short = defaultdict(list)
    for p in glob.glob(os.path.join(results, "fed", "fed_fedavg_*.json")):
        r = json.load(open(p))
        sp = "released" if "released" in r["config"]["split_csv"] else "grouped"
        short[sp].append(r["test"]["pooled"]["balanced_accuracy"])
    col = {"released": SERIES["random"], "grouped": SERIES["grouped"]}
    name = {"released": "Released split", "grouped": "Lesion-grouped re-split"}
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    for sp in ("released", "grouped"):
        if sp not in runs:
            continue
        rounds = sorted({h["round"] for hist in runs[sp] for h in hist})
        mat = np.array([[next((h["test_bacc"] for h in hist if h["round"] == rd), np.nan) for rd in rounds] for hist in runs[sp]])
        m = 100 * np.nanmean(mat, 0)
        ax.plot(rounds, m, color=col[sp], linewidth=2, label=f"{name[sp]}, 80 rounds (n={len(runs[sp])})")
        if len(runs[sp]) > 1:
            ax.fill_between(rounds, 100 * np.nanmin(mat, 0), 100 * np.nanmax(mat, 0), color=col[sp], alpha=0.15, linewidth=0)
        if short.get(sp):
            ax.plot([20], [100 * np.mean(short[sp])], "o", ms=7, mfc=SURF, mec=col[sp], mew=2,
                    label=f"{name[sp]}, 20-round runs (n={len(short[sp])})")
    ax.set_xlabel("Communication round")
    ax.set_ylabel("Balanced accuracy (%)")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    ax.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    fig.tight_layout()
    out = os.path.join(out_dir, "fig_fedlong.pdf")
    fig.savefig(out)
    fig.savefig(out.replace(".pdf", ".png"), dpi=150)
    print("wrote", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = load(a.results)
    bbs = [b for b in ("effb0", "vits", "resnet50") if any(k[0] == b for k in d)]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2,
                         "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
    # dumbbell chart: one row per method, dot per split, a thin line shows the gap; x need not start at 0
    nrows = [max(1, sum(1 for l in LOSS_ORDER if any((b, l, s) in d for s in SERIES))) for b in bbs]
    fig, axes = plt.subplots(len(bbs), 2, figsize=(7.0, 0.32 * sum(nrows) + 0.55 * len(bbs) + 0.4), sharex=True,
                             squeeze=False, gridspec_kw={"height_ratios": [n + 1.2 for n in nrows]})
    for i, b in enumerate(bbs):
        losses = [l for l in LOSS_ORDER if any((b, l, s) in d for s in SERIES)][::-1]
        y = np.arange(len(losses))
        for j, (key, title) in enumerate((("int", "Internal test partition"), ("ext", "Official ISIC 2018 test set"))):
            ax = axes[i][j]
            mm = {}
            for sp in SERIES:
                vals = [d[(b, l, sp)][key] for l in losses]
                mm[sp] = (100 * np.array([np.mean(v) if v else np.nan for v in vals]),
                          100 * np.array([np.std(v, ddof=1) if len(v) > 1 else 0.0 for v in vals]))
            for yi in range(len(losses)):
                ax.plot([mm["grouped"][0][yi], mm["random"][0][yi]], [yi - 0.09, yi + 0.09], color=INK2, linewidth=1, zorder=1)
            for sp, col in SERIES.items():
                m, e = mm[sp]
                off = 0.09 if sp == "random" else -0.09  # small vertical offset so equal values stay visible
                ax.errorbar(m, y + off, xerr=e if e.any() else None, fmt="o", ms=6, color=col, mec=SURF, mew=1.5,
                            ecolor=col, elinewidth=1, capsize=0, zorder=3,
                            label="Random image split" if sp == "random" else "Lesion-grouped split")
            ax.set_yticks(y, [LOSS_NAME[l] for l in losses])
            ax.set_ylim(-0.6, len(losses) - 0.4)
            ax.xaxis.grid(True, color=GRID, linewidth=0.6)
            ax.set_axisbelow(True)
            for s_ in ("top", "right", "left"):
                ax.spines[s_].set_visible(False)
            ax.tick_params(axis="y", length=0)
            ax.set_title(f"{BB_NAME[b]}: {title}", fontsize=8, color=INK, loc="left")
            if i == len(bbs) - 1:
                ax.set_xlabel("Balanced accuracy (%)")
    axes[0][0].legend(frameon=False, loc="lower left", fontsize=7, bbox_to_anchor=(0, 1.08), ncol=2)
    fig.tight_layout()
    out = os.path.join(a.out, "fig_inflation.pdf")
    fig.savefig(out)
    fig.savefig(out.replace(".pdf", ".png"), dpi=150)
    print("wrote", out)
    fig_fedlong(a.results, a.out)


if __name__ == "__main__":
    main()
