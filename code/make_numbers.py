"""Turn results JSON into LaTeX macros and tables for the paper. Every number in the paper comes from here.
Usage: python make_numbers.py --results ../results --out ../paper
Writes paper/numbers.tex (newcommand macros) and paper/tables/*.tex, plus results/central_summary.json.
"""
import argparse, glob, json, os, re
from collections import defaultdict

import numpy as np

LOSS_ORDER = ["ce", "wce", "focal", "cbfocal", "oversample", "logitadj"]
LOSS_NAME = {"ce": "CE", "wce": "Weighted CE", "focal": "Focal", "cbfocal": "CB focal",
             "oversample": "Oversampling", "logitadj": "Logit adjustment"}
BB_ORDER = ["effb0", "resnet50", "vits"]
BB_NAME = {"effb0": "EfficientNet-B0", "resnet50": "ResNet-50", "vits": "ViT-S/16"}
BB_MACRO = {"effb0": "EffB", "resnet50": "ResNet", "vits": "ViT"}
LOSS_MACRO = {"ce": "CE", "wce": "WCE", "focal": "Focal", "cbfocal": "CBF", "oversample": "Over", "logitadj": "LogitAdj"}
BS = "\\"


def macro(name, value):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    value = re.sub(r"^-(?=[0-9])", lambda _: BS + "ensuremath{-}", str(value))  # a minus sign, not a hyphen
    return f"{BS}newcommand{{{BS}{name}}}{{{value}}}\n"


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


# ----------------------------------------------------------------------------- audit
def audit_macros(a):
    h, f = a["ham10000"], a["flamby_fed_isic2019_released_split"]
    r = a["ham10000_random_80_20_split"]
    m = ""
    m += macro("hamImages", f"{h['images']:,}") + macro("hamLesions", f"{h['lesions']:,}")
    m += macro("hamMultiImages", f"{h['images_in_multi_image_lesions']:,}")
    dx = h["dx_counts"]
    m += macro("hamNvPct", pct(dx["nv"] / h["images"], 0)) + macro("hamDfPct", pct(dx["df"] / h["images"], 1))
    m += macro("hamRandLeakMean", pct(r["leaky_test_fraction_mean"])) + macro("hamRandLeakMin", pct(r["min"]))
    m += macro("hamRandLeakMax", pct(r["max"]))
    m += macro("fedTrain", f"{f['train_images']:,}") + macro("fedTest", f"{f['test_images']:,}")
    m += macro("fedSharedLesions", f"{f['lesion_ids_shared_train_test']:,}")
    m += macro("fedTrainWithTestLesion", f"{f['train_images_with_lesion_in_test']:,}")
    m += macro("fedLeakyTest", f"{f['test_images_with_same_lesion_in_train']:,}")
    m += macro("fedLeakPct", pct(f["leaky_test_fraction"]))
    m += macro("fedTotal", f"{f['train_images'] + f['test_images']:,}")
    for k, v in f["per_class"].items():
        m += macro("fedLeakClass" + k.capitalize(), pct(v["fraction"], 0))
    return m


def audit_table(a):
    f = a["flamby_fed_isic2019_released_split"]
    rows = [f"{c.replace('_', ' ')} & {v['train']:,} & {v['test']:,} & {v['leaky']:,} & {pct(v['fraction'])} {BS}{BS}"
            for c, v in f["per_center"].items()]
    tot = (f"{BS}midrule\nAll & {f['train_images']:,} & {f['test_images']:,} & "
           f"{f['test_images_with_same_lesion_in_train']:,} & {pct(f['leaky_test_fraction'])} {BS}{BS}")
    return (f"{BS}begin{{tabular}}{{lrrrr}}\n{BS}toprule\nCentre & Train & Test & Test images with lesion in train & {BS}% {BS}{BS}\n{BS}midrule\n"
            + "\n".join(rows) + "\n" + tot + f"\n{BS}bottomrule\n{BS}end{{tabular}}\n")


# ----------------------------------------------------------------------------- central runs
def load_central(results_dir):
    runs = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(results_dir, "central", "*.json"))):
        r = json.load(open(p))
        c = r["config"]
        split = "grouped" if "grouped" in c["split_csv"] else "random"
        runs[(c["backbone"], c["loss"], split)].append(r)
    return runs


def summarise(runs):
    out = {}
    for k, rs in runs.items():
        g = lambda f: np.array([f(r) for r in rs], dtype=float)
        out[k] = {
            "n": len(rs), "seeds": sorted(r["config"]["seed"] for r in rs),
            "bacc": g(lambda r: r["test"]["balanced_accuracy"]),
            "f1": g(lambda r: r["test"]["macro_f1"]),
            "auc": g(lambda r: r["test"]["macro_auc"]),
            "mel": g(lambda r: r["test"]["per_class_recall"]["mel"]),
            "ext_bacc": g(lambda r: r.get("ext_test", {}).get("balanced_accuracy", np.nan)),
            "ext_f1": g(lambda r: r.get("ext_test", {}).get("macro_f1", np.nan)),
            "ext_mel": g(lambda r: r.get("ext_test", {}).get("per_class_recall", {}).get("mel", np.nan)),
            "ext_n": g(lambda r: r.get("ext_test", {}).get("n", np.nan)),
        }
    return out


def ms(a, d=1):
    a = a[~np.isnan(a)]
    if len(a) == 0:
        return "--"
    return f"{100 * a.mean():.{d}f}" + (f" $\\pm$ {100 * a.std(ddof=1):.{d}f}" if len(a) > 1 else "")


def mean(a):
    a = a[~np.isnan(a)]
    return float(a.mean()) if len(a) else float("nan")


def ordered_keys(summ):
    keys = []
    for b in BB_ORDER:
        for l in LOSS_ORDER:
            for sp in ("random", "grouped"):
                if (b, l, sp) in summ:
                    keys.append((b, l, sp))
    return keys


def central_table(summ):
    lines, last_b = [], None
    for (b, l, sp) in ordered_keys(summ):
        v = summ[(b, l, sp)]
        if last_b is not None and b != last_b:
            lines.append(f"{BS}midrule")
        last_b = b
        lines.append(f"{BB_NAME[b]} & {LOSS_NAME[l]} & {sp} & {v['n']} & {ms(v['bacc'])} & {ms(v['f1'])} & "
                     f"{ms(v['mel'])} & {ms(v['auc'])} & {ms(v['ext_bacc'])} & {ms(v['ext_mel'])} {BS}{BS}")
    head = ("Backbone & Loss & Split & Seeds & Bal. acc. & Macro F1 & Mel. recall & Macro AUC & "
            f"Off. bal. acc. & Off. mel. recall {BS}{BS}")
    return (f"{BS}begin{{tabular}}{{lllrcccccc}}\n{BS}toprule\n & & & & {BS}multicolumn{{4}}{{c}}{{Internal test partition}} & "
            f"{BS}multicolumn{{2}}{{c}}{{Official ISIC 2018 test}} {BS}{BS}\n" + head + f"\n{BS}midrule\n"
            + "\n".join(lines) + f"\n{BS}bottomrule\n{BS}end{{tabular}}\n")


def pairs(summ):
    return [(b, l) for b in BB_ORDER for l in LOSS_ORDER if (b, l, "random") in summ and (b, l, "grouped") in summ]


def inflation_table(summ):
    lines = []
    for b, l in pairs(summ):
        r, g = summ[(b, l, "random")], summ[(b, l, "grouped")]
        d = lambda key: 100 * (mean(r[key]) - mean(g[key]))
        lines.append(f"{BB_NAME[b]} & {LOSS_NAME[l]} & {ms(r['bacc'])} & {ms(g['bacc'])} & {d('bacc'):+.1f} & "
                     f"{ms(r['ext_bacc'])} & {ms(g['ext_bacc'])} & {d('ext_bacc'):+.1f} & {d('mel'):+.1f} {BS}{BS}")
    return (f"{BS}begin{{tabular}}{{llccrccrr}}\n{BS}toprule\n & & {BS}multicolumn{{3}}{{c}}{{Internal test (bal. acc.)}} & "
            f"{BS}multicolumn{{3}}{{c}}{{Official ISIC 2018 test (bal. acc.)}} & Mel. recall {BS}{BS}\n"
            f"Backbone & Loss & Random & Grouped & $\\Delta$ & Random & Grouped & $\\Delta$ & $\\Delta$ internal {BS}{BS}\n{BS}midrule\n"
            + "\n".join(lines) + f"\n{BS}bottomrule\n{BS}end{{tabular}}\n")


def ranking_table(summ):
    """Per backbone: rank of each loss by internal bal. acc. under each split, and by official-test bal. acc.
    of the lesion-grouped models (the yardstick)."""
    lines = []
    for b in BB_ORDER:
        ls = [l for l in LOSS_ORDER if (b, l, "random") in summ and (b, l, "grouped") in summ]
        if len(ls) < 2:
            continue
        def ranks(key, sp):
            vals = {l: mean(summ[(b, l, sp)][key]) for l in ls}
            order = sorted(ls, key=lambda l: -vals[l])
            return {l: order.index(l) + 1 for l in ls}
        rr, rg, ro, rro = ranks("bacc", "random"), ranks("bacc", "grouped"), ranks("ext_bacc", "grouped"), ranks("ext_bacc", "random")
        for i, l in enumerate(ls):
            lines.append(f"{BB_NAME[b] if i == 0 else ''} & {LOSS_NAME[l]} & {rr[l]} & {rg[l]} & {ro[l]} & {rro[l]} {BS}{BS}")
        lines.append(f"{BS}midrule")
    if lines and lines[-1].endswith("midrule"):
        lines.pop()
    return (f"{BS}begin{{tabular}}{{llcccc}}\n{BS}toprule\n & & {BS}multicolumn{{2}}{{c}}{{Internal test}} & {BS}multicolumn{{2}}{{c}}{{Official test}} {BS}{BS}\n"
            f"Backbone & Loss & Random split & Grouped split & Grouped models & Random models {BS}{BS}\n{BS}midrule\n" + "\n".join(lines) + f"\n{BS}bottomrule\n{BS}end{{tabular}}\n")


def central_macros(summ, runs_global=None):
    m = ""
    ps = pairs(summ)
    if not ps:
        return m
    di = [100 * (mean(summ[(b, l, "random")]["bacc"]) - mean(summ[(b, l, "grouped")]["bacc"])) for b, l in ps]
    de = [100 * (mean(summ[(b, l, "random")]["ext_bacc"]) - mean(summ[(b, l, "grouped")]["ext_bacc"])) for b, l in ps]
    dm = [100 * (mean(summ[(b, l, "random")]["mel"]) - mean(summ[(b, l, "grouped")]["mel"])) for b, l in ps]
    m += macro("nPairs", str(len(ps)))
    m += macro("inflIntMean", f"{np.mean(di):.1f}") + macro("inflIntMin", f"{min(di):.1f}") + macro("inflIntMax", f"{max(di):.1f}")
    m += macro("inflExtMean", f"{np.mean(de):+.1f}") + macro("inflExtMin", f"{min(de):+.1f}") + macro("inflExtMax", f"{max(de):+.1f}")
    m += macro("inflMelMean", f"{np.mean(dm):.1f}") + macro("inflMelMin", f"{min(dm):.1f}") + macro("inflMelMax", f"{max(dm):.1f}")
    # gap between internal estimate and official test, per split (mean over pairs)
    gr = [100 * (mean(summ[(b, l, "random")]["bacc"]) - mean(summ[(b, l, "random")]["ext_bacc"])) for b, l in ps]
    gg = [100 * (mean(summ[(b, l, "grouped")]["bacc"]) - mean(summ[(b, l, "grouped")]["ext_bacc"])) for b, l in ps]
    m += macro("gapRandomMean", f"{np.mean(gr):+.1f}") + macro("gapGroupedMean", f"{np.mean(gg):+.1f}")
    m += macro("gapGroupedAbsMean", f"{np.mean(np.abs(gg)):.1f}") + macro("gapRandomAbsMean", f"{np.mean(np.abs(gr)):.1f}")
    seeds = sorted({s for v in summ.values() for s in v["seeds"]})
    m += macro("seedsDone", ", ".join(map(str, seeds)))
    m += macro("nRunsCentral", str(sum(v["n"] for v in summ.values())))
    ext_n = [x for v in summ.values() for x in v["ext_n"] if not np.isnan(x)]
    if ext_n:
        m += macro("extTestN", f"{int(ext_n[0]):,}")
    for b, l in ps:
        p = BB_MACRO[b] + LOSS_MACRO[l]
        r, g = summ[(b, l, "random")], summ[(b, l, "grouped")]
        m += macro(p + "RandInt", pct(mean(r["bacc"]))) + macro(p + "GrpInt", pct(mean(g["bacc"])))
        m += macro(p + "RandExt", pct(mean(r["ext_bacc"]))) + macro(p + "GrpExt", pct(mean(g["ext_bacc"])))
        m += macro(p + "RandMel", pct(mean(r["mel"]))) + macro(p + "GrpMel", pct(mean(g["mel"])))
        m += macro(p + "InflInt", f"{100 * (mean(r['bacc']) - mean(g['bacc'])):.1f}")
    # seed-level pairs (same backbone, loss and seed under both splits)
    sp_int, sp_ext = [], []
    for b, l in ps:
        r_s = {r["config"]["seed"]: r for r in runs_global[(b, l, "random")]}
        g_s = {r["config"]["seed"]: r for r in runs_global[(b, l, "grouped")]}
        for sd in sorted(set(r_s) & set(g_s)):
            sp_int.append(r_s[sd]["test"]["balanced_accuracy"] - g_s[sd]["test"]["balanced_accuracy"])
            sp_ext.append(r_s[sd]["ext_test"]["balanced_accuracy"] - g_s[sd]["ext_test"]["balanced_accuracy"])
    m += macro("nSeedPairs", str(len(sp_int)))
    m += macro("nSeedPairsIntPositive", str(sum(1 for x in sp_int if x > 0)))
    m += macro("nSeedPairsExtPositive", str(sum(1 for x in sp_ext if x > 0)))
    from scipy import stats as _st
    de_a = np.array(de)
    half = _st.t.ppf(0.975, len(de_a) - 1) * de_a.std(ddof=1) / np.sqrt(len(de_a))
    m += macro("inflExtCILow", f"{de_a.mean() - half:+.1f}") + macro("inflExtCIHigh", f"{de_a.mean() + half:+.1f}")
    di_a = np.array(di)
    half_i = _st.t.ppf(0.975, len(di_a) - 1) * di_a.std(ddof=1) / np.sqrt(len(di_a))
    m += macro("inflIntCILow", f"{di_a.mean() - half_i:.1f}") + macro("inflIntCIHigh", f"{di_a.mean() + half_i:.1f}")
    dme = [100 * (mean(summ[(b, l, "random")]["ext_mel"]) - mean(summ[(b, l, "grouped")]["ext_mel"])) for b, l in ps]
    m += macro("inflMelExtMean", f"{np.mean(dme):+.1f}")
    # pair closest to the median internal inflation, as a typical example
    med = np.median(di)
    bt, lt = ps[int(np.argmin([abs(x - med) for x in di]))]
    m += macro("typBackbone", BB_NAME[bt]) + macro("typLoss", LOSS_NAME[lt])
    for key, nm in (("bacc", "Int"), ("ext_bacc", "Ext")):
        m += macro("typRand" + nm, pct(mean(summ[(bt, lt, "random")][key]))) + macro("typGrp" + nm, pct(mean(summ[(bt, lt, "grouped")][key])))
    m += macro("nPairsIntPositive", str(sum(1 for x in di if x > 0)))
    m += macro("nPairsExtPositive", str(sum(1 for x in de if x > 0)))
    # rank agreement with the official test, using each split's own models as the reference too
    from scipy.stats import spearmanr as _sp
    for b in BB_ORDER:
        ls = [l for l in LOSS_ORDER if (b, l, "grouped") in summ and (b, l, "random") in summ]
        if len(ls) >= 3:
            own = _sp([mean(summ[(b, l, "random")]["bacc"]) for l in ls],
                      [mean(summ[(b, l, "random")]["ext_bacc"]) for l in ls]).correlation
            m += macro(BB_MACRO[b] + "RankRhoRandOwn", f"{own:.2f}")
    # rank agreement with the official test (grouped models as the yardstick), per backbone
    from scipy.stats import spearmanr
    for b in BB_ORDER:
        ls = [l for l in LOSS_ORDER if (b, l, "grouped") in summ and (b, l, "random") in summ]
        if len(ls) < 3:
            continue
        off = [mean(summ[(b, l, "grouped")]["ext_bacc"]) for l in ls]
        rr = spearmanr([mean(summ[(b, l, "random")]["bacc"]) for l in ls], off).correlation
        rg = spearmanr([mean(summ[(b, l, "grouped")]["bacc"]) for l in ls], off).correlation
        m += macro(BB_MACRO[b] + "RankRhoRand", f"{rr:.2f}") + macro(BB_MACRO[b] + "RankRhoGrp", f"{rg:.2f}")
        m += macro(BB_MACRO[b] + "NLosses", str(len(ls)))
    # loss with the largest internal inflation
    infl = {(b, l): mean(summ[(b, l, "random")]["bacc"]) - mean(summ[(b, l, "grouped")]["bacc"]) for b, l in ps}
    (bm, lm), vm = max(infl.items(), key=lambda kv: kv[1])
    m += macro("inflMaxLoss", LOSS_NAME[lm]) + macro("inflMaxBackbone", BB_NAME[bm])
    # backbone comparison on the losses every backbone has (CE and CB focal), lesion-grouped split
    common = [l for l in ("ce", "cbfocal") if all((b, l, "grouped") in summ for b in BB_ORDER)]
    if common:
        for b in BB_ORDER:
            gi = np.mean([mean(summ[(b, l, "grouped")]["bacc"]) for l in common])
            ge = np.mean([mean(summ[(b, l, "grouped")]["ext_bacc"]) for l in common])
            gm = np.mean([mean(summ[(b, l, "grouped")]["mel"]) for l in common])
            m += macro(BB_MACRO[b] + "CommonGrpInt", pct(gi)) + macro(BB_MACRO[b] + "CommonGrpExt", pct(ge))
            m += macro(BB_MACRO[b] + "CommonGrpMel", pct(gm))
        m += macro("commonLosses", " and ".join(LOSS_NAME[l] for l in common))
    # best loss per backbone and split
    for b in BB_ORDER:
        ls = [l for l in LOSS_ORDER if (b, l, "grouped") in summ and (b, l, "random") in summ]
        if not ls:
            continue
        for sp, key, tag in (("grouped", "bacc", "BestGrp"), ("random", "bacc", "BestRand"), ("grouped", "ext_bacc", "BestExt")):
            best = max(ls, key=lambda l: mean(summ[(b, l, sp)][key]))
            m += macro(BB_MACRO[b] + tag, LOSS_NAME[best])
    return m


def perclass_table(runs):
    cls = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
    lines = []
    for b in BB_ORDER:
        for l in LOSS_ORDER:
            rs = runs.get((b, l, "grouped"))
            if not rs:
                continue
            cells = []
            for c in cls:
                v = np.mean([r["test"]["per_class_recall"][c] for r in rs])
                cells.append(f"{100 * v:.0f}")
            lines.append(f"{BB_NAME[b]} & {LOSS_NAME[l]} & " + " & ".join(cells) + f" {BS}{BS}")
    return (f"{BS}begin{{tabular}}{{ll" + "c" * len(cls) + f"}}\n{BS}toprule\nBackbone & Loss & " + " & ".join(c.upper() for c in cls)
            + f" {BS}{BS}\n{BS}midrule\n" + "\n".join(lines) + f"\n{BS}bottomrule\n{BS}end{{tabular}}\n")


def split_size_macros(splits_dir):
    import csv
    m = ""
    rows = list(csv.DictReader(open(os.path.join(splits_dir, "ham_grouped_seed0.csv"))))
    for part in ("train", "val", "test"):
        m += macro("hamGrp" + part.capitalize() + "N", f"{sum(1 for r in rows if r['split'] == part):,}")
    m += macro("hamGrpTrainLesions", f"{len({r['lesion_id'] for r in rows if r['split'] == 'train'}):,}")
    rows = list(csv.DictReader(open(os.path.join(splits_dir, "ham_random_seed0.csv"))))
    m += macro("hamRandTrainLesions", f"{len({r['lesion_id'] for r in rows if r['split'] == 'train'}):,}")
    tests = []
    for sd in (0, 1, 2):
        rows = list(csv.DictReader(open(os.path.join(splits_dir, f"fedisic_grouped_seed{sd}.csv"))))
        tests.append(sum(1 for r in rows if r["fold"] == "test"))
    m += macro("fedGrpTestMin", f"{min(tests):,}") + macro("fedGrpTestMax", f"{max(tests):,}")
    return m


# ----------------------------------------------------------------------------- XAI
def load_xai3(results_dir):
    """Dedicated Grad-CAM runs (results/xai/xai_*.json, 3 seeds, with the 14x14 baseline)."""
    runs = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(results_dir, "xai", "xai_*.json"))):
        r = json.load(open(p))
        if "xai" not in r:
            continue
        c = r["config"]
        runs[(c["backbone"], c["loss"], "grouped" if "grouped" in c["split_csv"] else "random")].append(r)
    return runs


def _matched(x, b, kind):
    """Win rate against the smooth random baseline with the map's own grid (7x7 CNNs, 14x14 ViT)."""
    k14 = f"frac_images_cam_beats_s14_{kind}"
    if b == "vits" and k14 in x:
        return x[k14]
    return x[f"frac_images_cam_beats_smooth_{kind}"]


def xai_rows(runs):
    rows = []
    for (b, l, sp), rs in runs.items():
        for r in rs:
            if "xai" in r:
                rows.append((b, l, sp, r["config"]["seed"], r["xai"]))
    key = lambda t: (BB_ORDER.index(t[0]), LOSS_ORDER.index(t[1]), t[2] != "random")
    return sorted(rows, key=key)


def _other(x, b, kind):
    """Win rate against the smooth random baseline on the other grid (14x14 for the CNNs, 7x7 for the ViT)."""
    if b == "vits":
        return x[f"frac_images_cam_beats_smooth_{kind}"]
    return x.get(f"frac_images_cam_beats_s14_{kind}")


def xai_table(rows):
    lines = []
    groups = defaultdict(list)
    for b, l, sp, sd, x in rows:
        groups[(b, l, sp)].append(x)
    key = lambda t: (BB_ORDER.index(t[0]), LOSS_ORDER.index(t[1]), t[2] != "random")
    last_b = None
    for (b, l, sp) in sorted(groups, key=key):
        xs = groups[(b, l, sp)]
        f = lambda k: float(np.mean([x[k] for x in xs]))
        fm = lambda kind: pct(float(np.mean([_matched(x, b, kind) for x in xs])), 0)

        def fo(kind):
            v = [_other(x, b, kind) for x in xs]
            return "--" if any(t is None for t in v) else pct(float(np.mean(v)), 0)
        lift = float(np.mean([x["cam_in_mask_mean"] / x["mask_area_mean"] for x in xs]))
        if last_b is not None and b != last_b:
            lines.append(f"{BS}addlinespace")
        name = BB_NAME[b] if b != last_b else ""
        last_b = b
        lines.append(f"{name} & {LOSS_NAME[l]} & {sp} & {f('deletion_auc_cam'):.3f} & "
                     f"{fm('deletion')} & {fo('deletion')} & {pct(f('frac_images_cam_beats_random_deletion'), 0)} & "
                     f"{f('insertion_auc_cam'):.3f} & {fm('insertion')} & {fo('insertion')} & "
                     f"{pct(f('frac_images_cam_beats_random_insertion'), 0)} & "
                     f"{pct(f('cam_in_mask_mean'), 0)} & {lift:.2f} & "
                     f"{f('randomisation_spearman_mean'):.2f} {BS}{BS}")
    return (f"{BS}begin{{tabular}}{{lllcrrrcrrrrrr}}\n{BS}toprule\n"
            f" & & & {BS}multicolumn{{4}}{{c}}{{Deletion}} & {BS}multicolumn{{4}}{{c}}{{Insertion}} & "
            f"{BS}multicolumn{{2}}{{c}}{{Lesion mask}} & Rand. {BS}{BS}\n"
            f"{BS}cmidrule(lr){{4-7}}{BS}cmidrule(lr){{8-11}}{BS}cmidrule(lr){{12-13}}\n"
            f"Backbone & Loss & Split & AUC $\\downarrow$ & M & O & P & AUC $\\uparrow$ & M & O & P & In {BS}% & Ratio & $\\rho$ {BS}{BS}\n"
            f"{BS}midrule\n" + "\n".join(lines) + f"\n{BS}bottomrule\n{BS}end{{tabular}}\n")


def xai_macros(rows):
    if not rows:
        return ""
    m = macro("xaiN", str(rows[0][4]["n"]))
    g = [x for _, _, sp, _, x in rows if sp == "grouped"]
    allx = [x for *_, x in rows]
    f = lambda xs, k: float(np.mean([x[k] for x in xs]))
    m += macro("xaiInMaskMean", pct(f(allx, "cam_in_mask_mean"), 0)) + macro("xaiMaskAreaMean", pct(f(allx, "mask_area_mean"), 0))
    m += macro("xaiDelWinMean", pct(f(allx, "frac_images_cam_beats_smooth_deletion"), 0))
    m += macro("xaiInsWinMean", pct(f(allx, "frac_images_cam_beats_smooth_insertion"), 0))
    m += macro("xaiDelWinPixMean", pct(f(allx, "frac_images_cam_beats_random_deletion"), 0))
    m += macro("xaiInsWinPixMean", pct(f(allx, "frac_images_cam_beats_random_insertion"), 0))
    rho = [x["randomisation_spearman_mean"] for x in allx]
    m += macro("xaiRhoMin", f"{min(rho):.2f}") + macro("xaiRhoMax", f"{max(rho):.2f}")
    m += macro("xaiNRuns", str(len(rows)))
    m += macro("xaiNSeeds", str(len({sd for *_, sd, _ in rows})))
    m += macro("xaiSeedList", ", ".join(str(v) for v in sorted({sd for *_, sd, _ in rows})))
    n = rows[0][4]["n"]
    m += macro("xaiCIHalf", f"{100 * 1.96 * (0.25 / n) ** 0.5:.1f}")
    for b in BB_ORDER:
        xs = [x for bb, _, _, _, x in rows if bb == b]
        if not xs:
            continue
        p = "xai" + BB_MACRO[b]
        m += macro(p + "DelWin", pct(f(xs, "frac_images_cam_beats_smooth_deletion"), 0))
        m += macro(p + "InsWin", pct(f(xs, "frac_images_cam_beats_smooth_insertion"), 0))
        m += macro(p + "InMask", pct(f(xs, "cam_in_mask_mean"), 0))
        m += macro(p + "MaskArea", pct(f(xs, "mask_area_mean"), 0))
        m += macro(p + "N", str(len(xs)))
        m += macro(p + "Lift", f"{np.mean([x['cam_in_mask_mean'] / x['mask_area_mean'] for x in xs]):.2f}")
        m += macro(p + "InsWinMatched", pct(float(np.mean([_matched(x, b, "insertion") for x in xs])), 0))
        m += macro(p + "DelWinMatched", pct(float(np.mean([_matched(x, b, "deletion") for x in xs])), 0))
        half = 1.96 * (0.25 / n) ** 0.5
        for kind, K in (("insertion", "Ins"), ("deletion", "Del")):
            v = [_matched(x, b, kind) for x in xs]  # per-model win rates against the matched baseline
            m += macro(p + K + "WinMin", pct(min(v), 0)) + macro(p + K + "WinMax", pct(max(v), 0))
            m += macro(p + K + "WinBelowHalf", str(sum(t < 0.5 for t in v)))
            m += macro(p + K + "WinAboveChance", str(sum(t > 0.5 + half for t in v)))
            m += macro(p + K + "WinBelowChance", str(sum(t < 0.5 - half for t in v)))
    for b in BB_ORDER:
        xs = [x for bb, _, _, _, x in rows if bb == b]
        if xs:
            m += macro("xai" + BB_MACRO[b] + "Rho", f"{np.mean([x['randomisation_spearman_mean'] for x in xs]):.2f}")
            m += macro("xai" + BB_MACRO[b] + "InsWinList", ", ".join(pct(x["frac_images_cam_beats_smooth_insertion"], 0) for x in xs))
    for sp, st in (("random", "Rand"), ("grouped", "Grp")):
        xs = [x for _, _, s_, _, x in rows if s_ == sp]
        if xs:
            m += macro("xaiLift" + st, f"{np.mean([x['cam_in_mask_mean'] / x['mask_area_mean'] for x in xs]):.2f}")
            m += macro("xaiInMask" + st, pct(f(xs, "cam_in_mask_mean"), 0))
            m += macro("xaiInsWin" + st, pct(f(xs, "frac_images_cam_beats_smooth_insertion"), 0))
            m += macro("xaiDelWin" + st, pct(f(xs, "frac_images_cam_beats_smooth_deletion"), 0))
    for sp, st in (("random", "Rand"), ("grouped", "Grp"), (None, "All")):
        xs = [(bb, x) for bb, _, s_, _, x in rows if sp is None or s_ == sp]
        if xs:
            for kind, K in (("insertion", "Ins"), ("deletion", "Del")):
                m += macro("xai" + K + "WinMatched" + st, pct(float(np.mean([_matched(x, bb, kind) for bb, x in xs])), 0))
    return m


# ----------------------------------------------------------------------------- federated
FED_MODES = ["pooled", "fedavg", "fedprox", "local"]
FED_NAME = {"pooled": "Pooled (all data in one place)", "fedavg": "FedAvg", "fedprox": "FedProx",
            "local": "Local only (mean of 6 centres)"}
CENTRE = {"0": "BCN", "1": "HAM molemax", "2": "HAM modern", "3": "HAM rosendahl", "4": "MSK", "5": "HAM dias"}


def load_fed(results_dir):
    runs = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(results_dir, "fed", "*.json"))):
        r = json.load(open(p))
        c = r["config"]
        split = "released" if "released" in c["split_csv"] else "grouped"
        if c["mode"] == "local":
            vals = [v["pooled"]["balanced_accuracy"] for v in r["local"].values()]
            mel = [v["pooled"]["per_class_recall"]["MEL"] for v in r["local"].values()]
            site = [float(np.nanmean([m["balanced_accuracy"] for m in v["per_site"].values()])) for v in r["local"].values()]
            runs[(c["mode"], split)].append({"bacc": float(np.mean(vals)), "mel": float(np.mean(mel)),
                                             "site_bacc": float(np.mean(site)), "seed": c["seed"]})
        else:
            t = r["test"]
            runs[(c["mode"], split)].append({"bacc": t["pooled"]["balanced_accuracy"],
                                             "mel": t["pooled"]["per_class_recall"]["MEL"],
                                             "site_bacc": float(np.nanmean([m["balanced_accuracy"] for m in t["per_site"].values()])),
                                             "seed": c["seed"]})
    return runs


def fed_table(fr):
    lines = []
    for m in FED_MODES:
        if (m, "released") not in fr and (m, "grouped") not in fr:
            continue
        cell = lambda sp, k: ms(np.array([x[k] for x in fr.get((m, sp), [])], dtype=float))
        d = lambda k: (100 * (np.mean([x[k] for x in fr[(m, "released")]]) - np.mean([x[k] for x in fr[(m, "grouped")]]))
                       if (m, "released") in fr and (m, "grouped") in fr else float("nan"))
        dd = d("bacc")
        lines.append(f"{FED_NAME[m]} & {cell('released', 'bacc')} & {cell('grouped', 'bacc')} & "
                     f"{'--' if np.isnan(dd) else f'{dd:+.1f}'} & {cell('released', 'site_bacc')} & {cell('grouped', 'site_bacc')} & "
                     f"{cell('released', 'mel')} & {cell('grouped', 'mel')} {BS}{BS}")
    return (f"{BS}begin{{tabular}}{{lccrcccc}}\n{BS}toprule\n & {BS}multicolumn{{3}}{{c}}{{Bal. acc., pooled test (\\%)}} & "
            f"{BS}multicolumn{{2}}{{c}}{{Mean per-centre bal. acc.}} & {BS}multicolumn{{2}}{{c}}{{Melanoma recall}} {BS}{BS}\n"
            f"Training & Released & Grouped & $\\Delta$ & Released & Grouped & Released & Grouped {BS}{BS}\n{BS}midrule\n"
            + "\n".join(lines) + f"\n{BS}bottomrule\n{BS}end{{tabular}}\n")


def fed_macros(fr):
    m = ""
    tag = {"pooled": "Pooled", "fedavg": "FedAvg", "fedprox": "FedProx", "local": "Local"}
    for mode in FED_MODES:
        for sp, st in (("released", "Rel"), ("grouped", "Grp")):
            if (mode, sp) in fr:
                v = np.mean([x["bacc"] for x in fr[(mode, sp)]])
                m += macro("fed" + tag[mode] + st, pct(v))
        if (mode, "released") in fr and (mode, "grouped") in fr:
            dv = 100 * (np.mean([x["bacc"] for x in fr[(mode, "released")]]) - np.mean([x["bacc"] for x in fr[(mode, "grouped")]]))
            m += macro("fed" + tag[mode] + "Infl", f"{dv:.1f}")
    for sp, st in (("released", "Rel"), ("grouped", "Grp")):
        if ("pooled", sp) in fr and ("fedavg", sp) in fr:
            g = 100 * (np.mean([x["bacc"] for x in fr[("pooled", sp)]]) - np.mean([x["bacc"] for x in fr[("fedavg", sp)]]))
            m += macro("fedGapPooledFedAvg" + st, f"{g:.1f}")
        for mode in ("pooled", "fedavg"):
            if (mode, sp) in fr:
                m += macro("fed" + {"pooled": "Pooled", "fedavg": "FedAvg"}[mode] + "Site" + st,
                           pct(np.mean([x["site_bacc"] for x in fr[(mode, sp)]])))
    seeds = sorted({x["seed"] for v in fr.values() for x in v})
    m += macro("fedSeedsDone", ", ".join(map(str, seeds))) + macro("fedNRuns", str(sum(len(v) for v in fr.values())))
    return m


# ----------------------------------------------------------------------------- seen vs unseen lesions (per-image predictions)
def _ci(a):
    from scipy import stats
    a = np.asarray(a, dtype=float)
    m, se = a.mean(), a.std(ddof=1) / np.sqrt(len(a))
    t = stats.t.ppf(0.975, len(a) - 1)
    return 100 * m, 100 * (m - t * se), 100 * (m + t * se), int((a > 0).sum()), len(a)


def seen_unseen_parts(path):
    if not os.path.exists(path):
        return None
    d = json.load(open(path))
    rows = []
    C = d.get("central", {})
    groups = [("HAM10000 random split, all backbones", list(C.values()), "C")]
    for b in ("effb0", "resnet50", "vits"):
        groups.append((f"{BS}quad {BB_NAME.get(b, b)}", [v for k, v in C.items() if k.startswith(b + "_")], "C" + b))
    F = d.get("fed", {})
    for mode, nm in (("pooled", "Pooled"), ("fedavg", "FedAvg"), ("fedprox", "FedProx")):
        groups.append((f"Fed-ISIC2019 released fold, {nm}", [v for k, v in F.items() if f"_{mode}_" in k and k.startswith("fed_")], "F" + mode))
    return d, groups


def seen_unseen_table(parts):
    d, groups = parts
    lines = []
    for name, R, key in groups:
        if not R:
            continue
        mk = "random_model" if key.startswith("C") else "released_model"
        g = lambda f: 100 * np.mean([f(v) for v in R])
        cc = [v["common_unseen"] for v in R if "common_unseen" in v]
        gd = [c[mk]["balanced_accuracy"] - c["grouped_model"]["balanced_accuracy"] for c in cc]
        gap = _ci(gd) if len(cc) > 1 else None
        if gap and len(cc) < 5:  # too few runs for a t interval: show the range instead
            gap = (gap[0], 100 * min(gd), 100 * max(gd), None, None)
        lines.append(f"{name} & {len(R)} & {g(lambda v: v['seen_frac']):.1f} & {g(lambda v: v['all']['balanced_accuracy']):.1f} & "
                     f"{g(lambda v: v['seen']['balanced_accuracy']):.1f} & {g(lambda v: v['unseen']['balanced_accuracy']):.1f} & "
                     f"{g(lambda v: v['grouped_ref_bacc']):.1f} & "
                     + ((f"{gap[0]:+.1f} [{gap[1]:+.1f}, {gap[2]:+.1f}]" if gap[3] is not None else
                         f"{gap[0]:+.1f} (range {gap[1]:+.1f} to {gap[2]:+.1f})") if gap else "--") + f" {BS}{BS}")
    return (f"{BS}begin{{tabular}}{{lrrrrrrl}}\n{BS}toprule\n & & Seen-lesion & {BS}multicolumn{{3}}{{c}}{{Leaky-split model}} & "
            f"Grouped & Same images, {BS}{BS}\n"
            f"Models & Runs & test images ({BS}%) & All & Seen & Unseen & model & leaky $-$ grouped{BS}textsuperscript{{a}} {BS}{BS}\n{BS}midrule\n"
            + "\n".join(lines) + f"\n{BS}bottomrule\n{BS}end{{tabular}}\n")


def seen_unseen_macros(parts):
    d, groups = parts
    m = ""
    C = list(d["central"].values())
    tag = lambda x: f"{x:.1f}"
    m += macro("suNRuns", str(len(C))) + macro("suNMissing", str(42 - len(C)))
    m += macro("suSeenFrac", pct(np.mean([v["seen_frac"] for v in C])))
    for k, f in (("All", lambda v: v["all"]["balanced_accuracy"]), ("Seen", lambda v: v["seen"]["balanced_accuracy"]),
                 ("Unseen", lambda v: v["unseen"]["balanced_accuracy"]), ("Grouped", lambda v: v["grouped_ref_bacc"])):
        m += macro("su" + k, pct(np.mean([f(v) for v in C])))
    for k, arr in (("SeenMinusUnseen", [v["seen"]["balanced_accuracy"] - v["unseen"]["balanced_accuracy"] for v in C]),
                   ("AllMinusUnseen", [v["all"]["balanced_accuracy"] - v["unseen"]["balanced_accuracy"] for v in C]),
                   ("UnseenMinusGrouped", [v["unseen"]["balanced_accuracy"] - v["grouped_ref_bacc"] for v in C]),
                   ("Infl", [v["all"]["balanced_accuracy"] - v["grouped_ref_bacc"] for v in C])):
        mu, lo, hi, pos, n = _ci(arr)
        m += macro("su" + k, tag(mu)) + macro("su" + k + "Lo", tag(lo)) + macro("su" + k + "Hi", tag(hi))
        m += macro("su" + k + "Pos", str(pos)) + macro("su" + k + "N", str(n))
    cc = [v["common_unseen"] for v in C if "common_unseen" in v]
    for k, met in (("Common", "balanced_accuracy"), ("CommonFone", "macro_f1")):
        mu, lo, hi, pos, n = _ci([c["random_model"][met] - c["grouped_model"][met] for c in cc])
        m += macro("su" + k, tag(mu)) + macro("su" + k + "Lo", tag(lo)) + macro("su" + k + "Hi", tag(hi))
        m += macro("su" + k + "Pos", str(pos)) + macro("su" + k + "N", str(n))
    m += macro("suCommonRandModel", pct(np.mean([c["random_model"]["balanced_accuracy"] for c in cc])))
    m += macro("suCommonGrpModel", pct(np.mean([c["grouped_model"]["balanced_accuracy"] for c in cc])))
    m += macro("suGroupedOwnCommonRuns", pct(np.mean([v["grouped_ref_bacc"] for v in C if "common_unseen" in v])))
    m += macro("suCommonImgLo", str(min(c["random_model"]["n"] for c in cc))) + macro("suCommonImgHi", str(max(c["random_model"]["n"] for c in cc)))
    for b in ("effb0", "resnet50", "vits"):
        cb = [v["common_unseen"] for k, v in d["central"].items() if k.startswith(b + "_") and "common_unseen" in v]
        if len(cb) > 1:
            mu, lo, hi, pos, n = _ci([c["random_model"]["balanced_accuracy"] - c["grouped_model"]["balanced_accuracy"] for c in cb])
            m += macro("suCommon" + BB_MACRO[b], tag(mu)) + macro("suCommon" + BB_MACRO[b] + "Lo", tag(lo)) + macro("suCommon" + BB_MACRO[b] + "Hi", tag(hi))
    nv = [v["unseen"]["class_counts"].get("nv", 0) / v["unseen"]["n"] for v in C]
    m += macro("suUnseenNvShare", pct(np.mean(nv), 0))
    F = d.get("fed", {})
    for mode, nm in (("pooled", "Pooled"), ("fedavg", "FedAvg"), ("fedprox", "FedProx")):
        R = [v for k, v in F.items() if f"_{mode}_" in k and k.startswith("fed_")]
        if not R:
            continue
        for k, f in (("Seen", lambda v: v["seen"]["balanced_accuracy"]), ("Unseen", lambda v: v["unseen"]["balanced_accuracy"])):
            m += macro("suFed" + nm + k, pct(np.mean([f(v) for v in R])))
        cg = [v["common_unseen"]["released_model"]["balanced_accuracy"] - v["common_unseen"]["grouped_model"]["balanced_accuracy"] for v in R]
        m += macro("suFed" + nm + "Common", tag(100 * np.mean(cg)))
        m += macro("suFed" + nm + "CommonMin", tag(100 * min(cg))) + macro("suFed" + nm + "CommonMax", tag(100 * max(cg)))
        m += macro("suFed" + nm + "CommonGrpModel", pct(np.mean([v["common_unseen"]["grouped_model"]["balanced_accuracy"] for v in R])))
        m += macro("suFed" + nm + "CommonImgLo", str(min(v["common_unseen"]["grouped_model"]["n"] for v in R)))
        m += macro("suFed" + nm + "CommonImgHi", str(max(v["common_unseen"]["grouped_model"]["n"] for v in R)))
    return m


# ----------------------------------------------------------------------------- federated, longer budget
def load_fedlong(results_dir):
    runs = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(results_dir, "fedlong", "fedlong_*.json"))):
        r = json.load(open(p))
        c = r["config"]
        sp = "released" if "released" in c["split_csv"] else "grouped"
        h = {x["round"]: x["test_bacc"] for x in r.get("history", [])}
        runs[(c["mode"], sp)].append({"bacc": r["test"]["pooled"]["balanced_accuracy"], "seed": c["seed"], "rounds": c["rounds"],
                                      "hist": h, "mel": r["test"]["pooled"]["per_class_recall"]["MEL"],
                                      "site_bacc": float(np.nanmean([m["balanced_accuracy"] for m in r["test"]["per_site"].values()]))})
    return runs


def fedlong_table(fl, fr):
    lines = []
    for mode, nm in (("pooled", "Pooled"), ("fedavg", "FedAvg"), ("fedprox", "FedProx")):
        if (mode, "released") not in fl and (mode, "grouped") not in fl:
            continue
        rel, grp = fl.get((mode, "released"), []), fl.get((mode, "grouped"), [])
        budget = f"{rel[0]['rounds'] if rel else grp[0]['rounds']} {'epochs' if mode == 'pooled' else 'rounds'}"
        d = 100 * (np.mean([x["bacc"] for x in rel]) - np.mean([x["bacc"] for x in grp])) if rel and grp else float("nan")
        seeds = sorted({x["seed"] for x in rel + grp})
        # 20-round reference on the same seeds
        r20 = [x["bacc"] for x in fr.get((mode, "released"), []) if x["seed"] in seeds]
        g20 = [x["bacc"] for x in fr.get((mode, "grouped"), []) if x["seed"] in seeds]
        d20 = 100 * (np.mean(r20) - np.mean(g20)) if r20 and g20 else float("nan")
        lines.append(f"{nm} & {budget} & {', '.join(map(str, seeds))} & {ms(np.array([x['bacc'] for x in rel]))} & "
                     f"{ms(np.array([x['bacc'] for x in grp]))} & {d:+.1f} & {d20:+.1f} {BS}{BS}")
    return (f"{BS}begin{{tabular}}{{lllccrr}}\n{BS}toprule\n & & & {BS}multicolumn{{2}}{{c}}{{Bal. acc., longer budget ({BS}%)}} & "
            f"$\\Delta$ & $\\Delta$ at 20 {BS}{BS}\n"
            f"Training & Budget & Seeds & Released & Grouped & long & (same seeds) {BS}{BS}\n{BS}midrule\n"
            + "\n".join(lines) + f"\n{BS}bottomrule\n{BS}end{{tabular}}\n")


def fedlong_macros(fl, fr):
    m = ""
    tag = {"pooled": "Pooled", "fedavg": "FedAvg", "fedprox": "FedProx"}
    for mode in tag:
        for sp, st in (("released", "Rel"), ("grouped", "Grp")):
            xs = fl.get((mode, sp), [])
            if not xs:
                continue
            m += macro("fl" + tag[mode] + st, pct(np.mean([x["bacc"] for x in xs])))
            m += macro("fl" + tag[mode] + st + "Site", pct(np.mean([x["site_bacc"] for x in xs])))
            m += macro("fl" + tag[mode] + st + "Mel", pct(np.mean([x["mel"] for x in xs])))
            hs = [x["hist"] for x in xs if x["hist"]]
            if hs:
                last = max(hs[0])
                mid = last - 20
                gain = [h[last] - h[mid] for h in hs if last in h and mid in h]
                if gain:
                    m += macro("fl" + tag[mode] + st + "LastGain", f"{100 * np.mean(gain):.1f}")
                at20 = [h[20] for h in hs if 20 in h]
                if at20:
                    m += macro("fl" + tag[mode] + st + "AtTwenty", pct(np.mean(at20)))
                best = [max(h.values()) for h in hs]
                m += macro("fl" + tag[mode] + st + "Best", pct(np.mean(best)))
        if fl.get((mode, "released")) and fl.get((mode, "grouped")):
            dv = 100 * (np.mean([x["bacc"] for x in fl[(mode, "released")]]) - np.mean([x["bacc"] for x in fl[(mode, "grouped")]]))
            m += macro("fl" + tag[mode] + "Infl", f"{dv:.1f}")
            m += macro("fl" + tag[mode] + "Seeds", ", ".join(map(str, sorted({x["seed"] for x in fl[(mode, "released")]}))))
            m += macro("fl" + tag[mode] + "Budget", str(fl[(mode, "released")][0]["rounds"]))
    for sp, st in (("released", "Rel"), ("grouped", "Grp")):
        p_, f_ = fl.get(("pooled", sp)), [x for x in fl.get(("fedavg", sp), []) if x["seed"] in {y["seed"] for y in (fl.get(("pooled", sp)) or [])}]
        if p_ and f_:
            m += macro("flGapPooledFedAvg" + st, f"{100 * (np.mean([x['bacc'] for x in p_]) - np.mean([x['bacc'] for x in f_])):.1f}")
    # change from round 20 to the last round within the same long runs, and the released-minus-grouped
    # difference at round 20 of those runs (same seeds as the final difference)
    for mode in ("fedavg", "fedprox"):
        at20 = {}
        for sp, st in (("released", "Rel"), ("grouped", "Grp")):
            xs = [x for x in fl.get((mode, sp), []) if 20 in x["hist"]]
            if xs:
                ch = [100 * (x["bacc"] - x["hist"][20]) for x in xs]
                m += macro("fl" + tag[mode] + st + "ChangeLate", f"{np.mean(ch):+.1f}")
                at20[sp] = np.mean([x["hist"][20] for x in xs])
        if len(at20) == 2:
            m += macro("fl" + tag[mode] + "InflAtTwenty", f"{100 * (at20['released'] - at20['grouped']):.1f}")
    return m


def split_macros(splits_dir):
    import csv
    m, test_l, val_l = "", [], []
    for seed in (0, 1, 2):
        f = os.path.join(splits_dir, f"ham_random_seed{seed}.csv")
        if not os.path.exists(f):
            return ""
        rows = list(csv.DictReader(open(f)))
        tr = {r["lesion_id"] for r in rows if r["split"] == "train"}
        te = [r for r in rows if r["split"] == "test"]
        va = [r for r in rows if r["split"] == "val"]
        test_l.append(sum(r["lesion_id"] in tr for r in te) / len(te))
        val_l.append(sum(r["lesion_id"] in tr for r in va) / len(va))
    m += macro("splitRandTestLeakMin", pct(min(test_l))) + macro("splitRandTestLeakMax", pct(max(test_l)))
    m += macro("splitRandValLeakMin", pct(min(val_l))) + macro("splitRandValLeakMax", pct(max(val_l)))
    return m


# ----------------------------------------------------------------------------- near-duplicates
def neardup_macros(d):
    """Macros from results/neardup (code/neardup.py on Kaggle + the manual montage check)."""
    import csv
    sj = json.load(open(os.path.join(d, "summary.json")))
    m = ""
    sl = sj["same_lesion_pairs"]
    m += macro("ndSamePairs", f"{sl['n']:,}".replace(",", "{,}"))
    m += macro("ndSameCosMedian", f"{sl['cos_quantiles']['0.5']:.2f}")
    m += macro("ndSameCosPfive", f"{sl['cos_quantiles']['0.05']:.2f}")
    m += macro("ndSamePhashMedian", f"{sl['phash_percentiles']['p50']:.0f}")
    same, cross = [], []
    with open(os.path.join(d, "ham_pairs.csv")) as fh:
        for r in csv.DictReader(fh):
            (same if r["same_lesion"] == "True" else cross).append((float(r["cos"]), int(r["phash"]), r["id_i"], r["id_j"]))
    m += macro("ndSameExact", str(sum(c >= 0.99 for c, _, _, _ in same)))
    m += macro("ndCrossMaxCos", f"{max(c for c, _, _, _ in cross):.3f}")
    joint = [(i, j) for c, h, i, j in cross if c >= 0.93 and h <= 16]
    m += macro("ndCrossJointPairs", str(len(joint)))
    m += macro("ndCrossJointImages", str(len({x for pr in joint for x in pr})))
    m += macro("ndCrossJointPct", f"{100 * len({x for pr in joint for x in pr}) / sj['n_ham']:.2f}")
    t = sj["test_vs_ham"]
    m += macro("ndTestN", f"{t['n_test']:,}".replace(",", "{,}"))
    m += macro("ndTestNNinetyFive", str(t["cos>=0.95"]))
    m += macro("ndTestNNinetySeven", str(t["cos>=0.97"]))
    with open(os.path.join(d, "test_vs_ham.csv")) as fh:
        tr = list(csv.DictReader(fh))
    m += macro("ndTestMaxCos", f"{max(float(r['cos1']) for r in tr):.3f}")
    ph = [int(r["phash_min"]) for r in tr]
    m += macro("ndTestPhashMax", str(max(ph))) + macro("ndTestPhashMedian", f"{np.median(ph):.0f}")
    vp = os.path.join(d, "visual_check.json")
    if os.path.exists(vp):
        v = json.load(open(vp))
        h, te = v["ham_cross_lesion_top48"], v["test_vs_ham_top48"]
        m += macro("ndVisInspected", str(h["n_inspected"]))
        m += macro("ndVisCrossSame", str(len(h["same"])))
        m += macro("ndVisCrossPossible", str(len(h["possible"])))
        m += macro("ndVisTestSame", str(len(te["same"])))
        m += macro("ndVisTestPossible", str(len(te["possible"])))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    m = "% generated by code/make_numbers.py; do not edit by hand\n"
    audit = json.load(open(os.path.join(a.results, "audit", "audit_leakage.json")))
    m += audit_macros(audit)
    m += split_macros(os.path.join(a.results, "..", "splits"))
    m += split_size_macros(os.path.join(a.results, "..", "splits"))
    open(os.path.join(a.out, "tables", "audit_fedisic.tex"), "w").write(audit_table(audit))
    runs = load_central(a.results)
    summ = summarise(runs)
    if summ:
        open(os.path.join(a.out, "tables", "central.tex"), "w").write(central_table(summ))
        open(os.path.join(a.out, "tables", "inflation.tex"), "w").write(inflation_table(summ))
        open(os.path.join(a.out, "tables", "ranking.tex"), "w").write(ranking_table(summ))
        open(os.path.join(a.out, "tables", "perclass.tex"), "w").write(perclass_table(runs))
        m += central_macros(summ, runs)
        json.dump({f"{b}|{l}|{sp}": {k: (v[k].tolist() if hasattr(v[k], "tolist") else v[k]) for k in v}
                   for (b, l, sp), v in summ.items()}, open(os.path.join(a.results, "central_summary.json"), "w"), indent=1)
    xr = load_xai3(a.results)
    rows = xai_rows(xr) if xr else xai_rows(runs)
    if rows:
        open(os.path.join(a.out, "tables", "xai.tex"), "w").write(xai_table(rows))
        m += xai_macros(rows)
    if xr:  # retrained Grad-CAM models vs the main runs of the same configuration and seed
        dd = []
        for q in glob.glob(os.path.join(a.results, "xai", "xai_*.json")):
            r = json.load(open(q))
            mp = os.path.join(a.results, "central", r["config"]["run_id"][4:] + ".json")
            if os.path.exists(mp):
                dd.append(100 * (r["test"]["balanced_accuracy"] - json.load(open(mp))["test"]["balanced_accuracy"]))
        if dd:
            m += macro("xaiRetrainDiffMean", f"{np.mean(dd):+.1f}".replace("+0.0", "0.0").replace("-0.0", "0.0"))
            m += macro("xaiRetrainDiffMin", f"{min(dd):+.1f}") + macro("xaiRetrainDiffMax", f"{max(dd):+.1f}")
            m += macro("xaiRetrainN", str(len(dd)))
    fr = load_fed(a.results)
    if fr:
        open(os.path.join(a.out, "tables", "fed.tex"), "w").write(fed_table(fr))
        m += fed_macros(fr)
    fl = load_fedlong(a.results)
    if fl:
        open(os.path.join(a.out, "tables", "fedlong.tex"), "w").write(fedlong_table(fl, fr))
        m += fedlong_macros(fl, fr)
    su = seen_unseen_parts(os.path.join(a.results, "seen_unseen.json"))
    if su:
        open(os.path.join(a.out, "tables", "seenunseen.tex"), "w").write(seen_unseen_table(su))
        m += seen_unseen_macros(su)
    nd = os.path.join(a.results, "neardup")
    if os.path.exists(os.path.join(nd, "summary.json")):
        m += neardup_macros(nd)
    open(os.path.join(a.out, "numbers.tex"), "w").write(m)
    # typeset negative numbers in the tables with a minus sign, not a hyphen
    for f in glob.glob(os.path.join(a.out, "tables", "*.tex")):
        t = open(f).read()
        open(f, "w").write(re.sub(r"(?<![\w$\-])-(?=\d)", r"$-$", t))
    print("macros:", m.count("newcommand"), "central configs:", len(summ), "xai runs:", len(rows))


if __name__ == "__main__":
    main()
