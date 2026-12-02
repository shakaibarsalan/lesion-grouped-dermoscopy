"""Build the self-contained Colab/Kaggle notebook from the .py files in this folder.
Usage: python build_notebook.py  -> skin_leakage_colab.ipynb
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = ["skinbench.py", "make_splits.py", "prepare_data.py", "audit_leakage.py", "grid.py"]


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": t.strip("\n").splitlines(True)}


cells = [md("""
# Leakage-free skin lesion benchmark (HAM10000, Fed-ISIC2019)

Runs on a free Colab or Kaggle T4 GPU. Run the cells top to bottom.
1. Setup writes the code files into `/content/sb`.
2. Data downloads HAM10000 (ISIC 2018 Task 3 training images), the official ISIC 2018 Task 3 test set, the HAM10000 lesion masks and the metadata, and builds 256x256 caches (about 10 minutes).
3. Splits rebuilds the lesion-grouped and random splits and the leakage audit.
4. Smoke test: one short run.
5. Grid: the real runs. Each finished run is saved as JSON and skipped if the cell is run again.
6. Export prints all result JSON files as base64 so they can be copied out.

Data licences: HAM10000 and ISIC are CC BY-NC 4.0 (research use, cite the dataset papers).
"""),
         code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
import importlib, subprocess, sys
if importlib.util.find_spec("timm") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm"], check=True)
import os
os.makedirs("/content/sb", exist_ok=True)
os.chdir("/content/sb")
""")]
for f in FILES:
    src = open(os.path.join(HERE, f)).read()
    cells.append(code(f"%%writefile /content/sb/{f}\n" + src))
cells += [
    code("""
# DATA (about 3 GB download + cache building)
import os, sys
os.chdir("/content/sb"); sys.path.insert(0, "/content/sb")
DATA = "/content/data"
!mkdir -p {DATA} && find {DATA} -maxdepth 1 -name "*.zip" -size -100k -delete
!python prepare_data.py --root {DATA}
"""),
    code("""
# SPLITS + LEAKAGE AUDIT (metadata only)
!python audit_leakage.py --out /content/results/audit/audit_leakage.json --cache {DATA}/meta
!python make_splits.py --cache {DATA}/meta --out {DATA}/splits
!md5sum {DATA}/splits/ham_grouped_seed0.csv {DATA}/splits/fedisic_grouped_seed0.csv
"""),
    code("""
# SMOKE TEST: 1 epoch, EfficientNet-B0, plain CE, lesion-grouped seed 0
import importlib, skinbench, grid
importlib.reload(skinbench); importlib.reload(grid)
r = grid.central("smoke_effb0_ce_grouped_s0", backbone="effb0", loss="ce", split="grouped", seed=0, epochs=1,
                 out_dir="/content/results/smoke")
print({k: r["test"][k] for k in ("balanced_accuracy", "macro_f1", "macro_auc")}, "wall_s", r["wall_s"])
"""),
    code("""
# GRID: central runs (ordered by priority; finished runs are skipped)
import importlib, skinbench, grid
importlib.reload(skinbench); importlib.reload(grid)
grid.run_grid(grid.central_plan(), out_dir="/content/results/central")
"""),
    code("""
# EXPORT: print all result JSON (no probabilities) as base64 chunks
import grid; grid.export("/content/results")
"""),
]
nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = os.path.join(HERE, "skin_leakage_colab.ipynb")
json.dump(nb, open(out, "w"), indent=1)
print("wrote", out, len(cells), "cells")
