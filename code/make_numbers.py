"""Turn results JSON into LaTeX macros and tables for the paper. Every number in the paper comes from here.
Usage: python make_numbers.py --results ../results --out ../paper
Writes paper/numbers.tex (\\newcommand macros) and paper/tables/*.tex.
"""
import argparse, glob, json, os, re
from collections import defaultdict

import numpy as np


def macro(name, value):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    return f"\\newcommand{{\\{name}}}{{{value}}}\n"


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def audit_macros(a):
    h, f = a["ham10000"], a["flamby_fed_isic2019_released_split"]
    r = a["ham10000_random_80_20_split"]
    m = ""
    m += macro("hamImages", f"{h['images']:,}") + macro("hamLesions", f"{h['lesions']:,}")
    m += macro("hamMultiImages", f"{h['images_in_multi_image_lesions']:,}")
    m += macro("hamRandLeakMean", pct(r["leaky_test_fraction_mean"])) + macro("hamRandLeakMin", pct(r["min"]))
    m += macro("hamRandLeakMax", pct(r["max"]))
    m += macro("fedTrain", f"{f['train_images']:,}") + macro("fedTest", f"{f['test_images']:,}")
    m += macro("fedSharedLesions", f"{f['lesion_ids_shared_train_test']:,}")
    m += macro("fedTrainWithTestLesion", f"{f['train_images_with_lesion_in_test']:,}")
    m += macro("fedLeakyTest", f"{f['test_images_with_same_lesion_in_train']:,}")
    m += macro("fedLeakPct", pct(f["leaky_test_fraction"]))
    for k, v in f["per_class"].items():
        m += macro("fedLeakClass" + k.capitalize(), pct(v["fraction"], 0))
    return m


def audit_table(a):
    f = a["flamby_fed_isic2019_released_split"]
    rows = []
    for c, v in f["per_center"].items():
        rows.append(f"{c.replace('_', ' ')} & {v['train']:,} & {v['test']:,} & {v['leaky']:,} & {pct(v['fraction'])} \\\\")
    tot = f"\\midrule\nAll & {f['train_images']:,} & {f['test_images']:,} & {f['test_images_with_same_lesion_in_train']:,} & {pct(f['leaky_test_fraction'])} \\\\"
    return ("\\begin{tabular}{lrrrr}\n\\toprule\nCentre & Train & Test & Test images whose lesion is in train & \\% \\\\\n\\midrule\n"
            + "\n".join(rows) + "\n" + tot + "\n\\bottomrule\n\\end{tabular}\n")


def central_summary(results_dir):
    """mean/std over seeds for every (backbone, loss, split) found."""
    runs = defaultdict(list)
    for p in glob.glob(os.path.join(results_dir, "central", "*.json")):
        r = json.load(open(p))
        c = r["config"]
        split = "grouped" if "grouped" in c["split_csv"] else "random"
        runs[(c["backbone"], c["loss"], split)].append(r)
    out = {}
    for k, rs in sorted(runs.items()):
        get = lambda f: np.array([f(r) for r in rs], dtype=float)
        out[k] = {
            "n": len(rs),
            "bacc": get(lambda r: r["test"]["balanced_accuracy"]),
            "f1": get(lambda r: r["test"]["macro_f1"]),
            "auc": get(lambda r: r["test"]["macro_auc"]),
            "mel": get(lambda r: r["test"]["per_class_recall"]["mel"]),
            "ext_bacc": get(lambda r: r.get("ext_test", {}).get("balanced_accuracy", np.nan)),
            "ext_mel": get(lambda r: r.get("ext_test", {}).get("per_class_recall", {}).get("mel", np.nan)),
        }
    return out


def ms(a, d=1):
    a = a[~np.isnan(a)]
    if len(a) == 0:
        return "--"
    return f"{100 * a.mean():.{d}f}" + (f" $\\pm$ {100 * a.std(ddof=1):.{d}f}" if len(a) > 1 else "")


def central_table(summ):
    lines = []
    for (b, l, sp), v in summ.items():
        lines.append(f"{b} & {l} & {sp} & {v['n']} & {ms(v['bacc'])} & {ms(v['f1'])} & {ms(v['mel'])} & {ms(v['auc'])} & {ms(v['ext_bacc'])} \\\\")
    return ("\\begin{tabular}{lllrccccc}\n\\toprule\nBackbone & Loss & Split & Seeds & Bal. acc. & Macro F1 & Melanoma recall & Macro AUC & Official test bal. acc. \\\\\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


def inflation_table(summ):
    """random minus grouped, internal test vs official test, for every (backbone, loss) with both splits."""
    lines = []
    for (b, l, sp), v in summ.items():
        if sp != "grouped" or (b, l, "random") not in summ:
            continue
        r = summ[(b, l, "random")]
        d = lambda key: 100 * (np.nanmean(r[key]) - np.nanmean(v[key]))
        lines.append(f"{b} & {l} & {ms(r['bacc'])} & {ms(v['bacc'])} & {d('bacc'):+.1f} & {ms(r['ext_bacc'])} & {ms(v['ext_bacc'])} & {d('ext_bacc'):+.1f} & {d('mel'):+.1f} \\\\")
    return ("\\begin{tabular}{llccrccrr}\n\\toprule\n & & \\multicolumn{3}{c}{Internal test (bal. acc.)} & \\multicolumn{3}{c}{Official ISIC 2018 test (bal. acc.)} & Mel. recall \\\\\n"
            "Backbone & Loss & Random & Grouped & $\\Delta$ & Random & Grouped & $\\Delta$ & $\\Delta$ internal \\\\\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "tables"), exist_ok=True)
    m = "% generated by code/make_numbers.py; do not edit by hand\n"
    audit = json.load(open(os.path.join(a.results, "audit", "audit_leakage.json")))
    m += audit_macros(audit)
    open(os.path.join(a.out, "tables", "audit_fedisic.tex"), "w").write(audit_table(audit))
    summ = central_summary(a.results)
    if summ:
        open(os.path.join(a.out, "tables", "central.tex"), "w").write(central_table(summ))
        open(os.path.join(a.out, "tables", "inflation.tex"), "w").write(inflation_table(summ))
        json.dump({f"{b}|{l}|{sp}": {k: (v[k].tolist() if hasattr(v[k], "tolist") else v[k]) for k in v}
                   for (b, l, sp), v in summ.items()}, open(os.path.join(a.results, "central_summary.json"), "w"), indent=1)
    open(os.path.join(a.out, "numbers.tex"), "w").write(m)
    print("macros:", m.count("newcommand"), "central configs:", len(summ))


if __name__ == "__main__":
    main()
