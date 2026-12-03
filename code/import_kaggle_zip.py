"""Import a Kaggle "Download output" zip into results/.

  results/central/xai_*.json        -> results/xai/        (+ *_xai.csv, *_testprobs.npz, *_extprobs.npz)
  results/fed/fedlong_*.json        -> results/fedlong/    (+ *_testprobs.npz)
  neardup/*                         -> results/neardup/
Other files are left in the extraction folder. Paths with '..' or absolute paths are refused.
Usage: python -I code/import_kaggle_zip.py <zip> <extract_dir>
"""
import os, shutil, sys, zipfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def main(zpath, xdir):
    z = zipfile.ZipFile(zpath)
    names = z.namelist()
    bad = [n for n in names if n.startswith("/") or ".." in n.split("/")]
    if bad:
        raise SystemExit(f"refusing zip with unsafe paths: {bad[:3]}")
    z.extractall(xdir)
    moved = {}
    for n in names:
        src = os.path.join(xdir, n)
        if not os.path.isfile(src):
            continue
        base = os.path.basename(n)
        if base.startswith("xai_"):
            dst = os.path.join(ROOT, "results", "xai")
        elif base.startswith("fedlong_"):
            dst = os.path.join(ROOT, "results", "fedlong")
        elif n.startswith("neardup/"):
            dst = os.path.join(ROOT, "results", "neardup")
        else:
            continue
        os.makedirs(dst, exist_ok=True)
        shutil.copy2(src, os.path.join(dst, base))
        moved[dst] = moved.get(dst, 0) + 1
    for d, k in moved.items():
        print(f"{k:4d} files -> {os.path.relpath(d, ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
