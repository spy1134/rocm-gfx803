#!/usr/bin/env python3
"""benchcmp.py BENCHDIR PREFIX...: llmbench.py results side by side, one column per BENCHDIR/PREFIX*.json (in file
order): mean generation tok/s of the greedy set, prompt tok/s of the 2k and 8k reads, and whether each greedy text
equals the first column's."""
import glob, json, os, sys, statistics as st
d = sys.argv[1]
files = [f for p in sys.argv[2:] for f in sorted(glob.glob(os.path.join(d, p + "*.json")), key=os.path.getmtime)]
runs = {os.path.basename(f)[:-5]: json.load(open(f))["results"] for f in files}
ref = next(iter(runs.values()))
reft = {r["id"]: r["text"] for r in ref if r["kind"] == "greedy"}
print(f"{'run':18s} {'gen tok/s':>9s} {'p2k':>7s} {'p8k':>7s}  greedy texts = first column")
for name, rs in runs.items():
    g = [r for r in rs if r["kind"] == "greedy"]
    p2 = [r["pp"] for r in rs if r["kind"] == "p2k"]
    p8 = [r["pp"] for r in rs if r["kind"] == "p8k"]
    same = sum(reft.get(r["id"]) == r["text"] for r in g)
    print(f"{name:18s} {st.mean(r['tg'] for r in g):9.2f} {st.mean(p2):7.1f} {st.mean(p8):7.1f}  {same}/{len(g)}")
