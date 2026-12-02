"""Unpack the base64 tarball printed by grid.export() (saved from the Colab cell output) into results/.
Usage: python import_results.py SAVED_OUTPUT_FILE --dest ../results
The saved file may be a JSON string from the browser tool; markers ===B64START=== / ===B64END=== are searched.
"""
import argparse, base64, hashlib, io, json, os, re, tarfile

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("--dest", required=True)
a = ap.parse_args()
raw = open(a.src).read()
try:
    raw = json.loads(raw)
    if isinstance(raw, list):
        raw = "\n".join(map(str, raw))
except Exception:
    pass
m = re.search(r"MD5 ([0-9a-f]{32})", raw)
body = raw.split("===B64START===")[1].split("===B64END===")[0]
data = base64.b64decode("".join(body.split()))
if m and hashlib.md5(data).hexdigest() != m.group(1):
    raise SystemExit("MD5 mismatch: transfer incomplete")
with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
    names = []
    for mem in tf.getmembers():
        if not mem.isfile() or not mem.name.endswith(".json") or mem.name.startswith("/") or ".." in mem.name:
            continue
        out = os.path.join(a.dest, mem.name)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "wb") as f:
            f.write(tf.extractfile(mem).read())
        names.append(mem.name)
print(f"imported {len(names)} JSON files into {a.dest}; md5 ok")
