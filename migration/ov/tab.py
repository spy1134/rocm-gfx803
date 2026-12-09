#!/usr/bin/env python3
"""tab.py OUTDIR PREFIX: median (and min) server prompt_ms per prompt for every OUTDIR/PREFIX*.json of rep.py,
columns = runs, ratio to the first run."""
import json, glob, os, sys, statistics as st
d, pre = sys.argv[1], sys.argv[2]
runs = sorted(glob.glob(os.path.join(d, pre + "*.json")), key=os.path.getmtime)
data = {os.path.basename(f)[:-5]: json.load(open(f)) for f in runs}
ids = []; n = {}
for r in next(iter(data.values())):
    if r["id"] not in ids: ids.append(r["id"]); n[r["id"]] = r["prompt_n"]
names = list(data)
print(f"{'prompt':8s} {'tok':>4s} " + " ".join(f"{x:>16s}" for x in names))
for i in ids:
    cells = []
    for nm in names:
        xs = sorted(r["prompt_ms"] for r in data[nm] if r["id"] == i)
        cells.append(f"{st.median(xs):8.1f} ({xs[0]:6.1f})")
    print(f"{i:8s} {n[i]:4d} " + " ".join(cells))
print("median prompt_ms (min of the rounds in brackets)")
