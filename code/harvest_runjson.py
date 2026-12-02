"""Save RUNJSON lines (scraped from the Colab grid cell output) as results/<subdir>/<run_id>.json.
Usage: python harvest_runjson.py SAVED_OUTPUT --dest ../results/central
"""
import argparse, json, os
ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("--dest", required=True); a = ap.parse_args()
raw = open(a.src).read()
try:
    v = json.loads(raw)
    raw = v if isinstance(v, str) else "\n".join(map(str, v))
except Exception:
    pass
os.makedirs(a.dest, exist_ok=True)
n = new = 0
for line in raw.splitlines():
    if line.startswith("RUNJSON "):
        r = json.loads(line[8:])
        rid = r["config"]["run_id"]
        out = os.path.join(a.dest, rid + ".json")
        n += 1
        if not os.path.exists(out):
            new += 1
        json.dump(r, open(out, "w"), indent=1)
print(f"{n} runs found, {new} new, saved in {a.dest}")
