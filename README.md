# Lesion-grouped dermoscopy benchmark

Code, data splits and results for the paper:

**Lesion-Grouped Benchmarking of Class Imbalance Handling, Transfer Learning, Explainable Artificial Intelligence and Federated Learning for Dermoscopic Skin Cancer Classification**
Muhammad Husnain, Muhammad Shakaib Arsalan, Muhammad Rumaan. Department of Computer Science, University of Management and Technology, Lahore.

The paper is under review. The PDF will be added here after the decision.

## What the study found

Dermoscopy datasets often hold several photos of the same lesion. HAM10000 has 10,015 images of 7,470 lesions, and with a random image-level split 34.6% to 35.6% of test images have a photo of the same lesion in training. In the released split of the Fed-ISIC2019 federated benchmark the figure is 65.9%.

We ran four common comparisons (six class-imbalance methods, three ImageNet backbones, Grad-CAM explanations and federated learning) twice: once on a random split and once on a lesion-grouped split of the same data. The central models were also scored on the official ISIC 2018 test set as a common reference.

- Over 42 seed-matched pairs, the random split raised internal balanced accuracy by 11.3 points on average, but moved official-test performance by only +0.8 points (95% interval -0.2 to +1.8).
- Random-split models scored 8.2 points higher on test images whose lesion was in training. On images unseen by both models they led the grouped models by 2.1 points.
- On Fed-ISIC2019, pooled training lost 19.8 points and FedAvg 10.0 points on a lesion-grouped re-split compared with the released split. With 80 rounds instead of 20, the FedAvg difference grew to 18.0 points.

## What is in here

- `code/`: everything that ran.
  - `skinbench.py`: training for central and federated runs, plus the Grad-CAM checks.
  - `grid.py`: the run plans.
  - `make_splits.py`, `audit_leakage.py`, `prepare_data.py`: splits, the leakage audit and data preparation.
  - `neardup.py`, `seen_unseen.py`: the near-duplicate search and the seen versus unseen lesion analysis.
  - `make_numbers.py`, `make_figures.py`: turn `results/` into the paper's numbers, tables and figures.
  - `skin_leakage_colab.ipynb`: the Colab notebook used for the seed-0 runs. `build_notebook.py` and `build_kaggle.py` build the notebooks from the `.py` files.
- `kaggle/`: the Kaggle kernels that ran everything else (seeds 1 and 2, ResNet-50, Fed-ISIC2019, Grad-CAM over three seeds, 80-round federated runs). Each `.py` carries the code as a base64 tarball, so it runs on its own.
- `splits/`: the split files (HAM10000 random and lesion-grouped, seeds 0 to 2; Fed-ISIC2019 released and lesion-grouped, seeds 0 to 2) and `SPLITS_REPORT.txt`.
- `results/`: one JSON per run (84 central, 24 federated, 10 federated with 80 rounds, 36 Grad-CAM runs), per-image test predictions (`*_testprobs.npz`, `*_extprobs.npz`) where they were saved, the leakage audit, the seen and unseen analysis, and the near-duplicate search. `results/excluded_resnet50_a1/` keeps two ResNet-50 runs that under-fitted; they are not used in the paper.
- `paper/`: `numbers.tex`, `tables/` and `figures/`, exactly as `make_numbers.py` and `make_figures.py` write them.

## Reproducing

Numbers, tables and figures from the saved results (no GPU needed):

```bash
uv run --no-project --with numpy --with scipy python -I code/make_numbers.py --results results --out paper
uv run --no-project --with numpy --with matplotlib python -I code/make_figures.py --results results --out paper/figures
```

Seen and unseen lesion analysis (rewrites `results/seen_unseen.json` from the saved per-image predictions):

```bash
uv run --no-project --with numpy --with pandas python -I code/seen_unseen.py results/central results/fed
```

Training on Kaggle: New Notebook, then File > Import Notebook and pick a `.ipynb` from `kaggle/<name>/`. Set the accelerator to GPU T4 x2 and turn Internet on. Add the dataset `kmader/skin-cancer-mnist-ham10000`, and also `andrewmvd/isic-2019` for the federated kernels. Then Save Version > Save & Run All. Rough times: `skin-central-s12` 4.5 h, `skin-r50-fed` 4.3 h, `skin-xai3` 3 h, `skin-fedlong` 6.5 h.

Finished runs are printed as `RUNJSON` lines in the log (`code/harvest_runjson.py` saves them as JSON files). For a downloaded output zip, use `python3 -I code/import_kaggle_zip.py output.zip /tmp/out`.

Training on Colab: upload `code/skin_leakage_colab.ipynb`, choose a T4 GPU runtime and run all cells.

## Data and licences

No dermoscopy images are stored here, except the four near-duplicate montages in `results/neardup/`. The data come from HAM10000 (Tschandl et al., 2018, Harvard Dataverse doi:10.7910/DVN/DBW86T), the ISIC 2018 Task 3 test set and ISIC 2019 through the FLamby Fed-ISIC2019 benchmark. These are released under CC BY-NC 4.0.

The code is under the MIT licence (`LICENSE`). The split files, results, montages, tables and figures are derived from those datasets and keep CC BY-NC 4.0 (`LICENSE-DATA`).
