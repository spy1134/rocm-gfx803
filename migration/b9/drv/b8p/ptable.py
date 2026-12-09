#!/usr/bin/env python3
"""ptable.py OUT: prompt read speed per configuration from OUT/bench/u-*.json (pp.py output; the warm-up excluded),
mean over the rounds, and from OUT/prof/*/pseg.txt the per-request summary lines of the traces."""
import collections, glob, json, os, re, sys

out = sys.argv[1]
rows = collections.defaultdict(lambda: collections.defaultdict(list))
for f in sorted(glob.glob(os.path.join(out, "bench", "u-*.json"))):
    label = os.path.basename(f)[:-5]
    m = re.match(r"u-(\w+)-(gemma|q35)-(\d)", label)
    if not m:
        continue
    for r in json.load(open(f)):
        if r["rep"] > 0:
            rows[(m.group(2), m.group(1))][r["kind"]].append((r["pp"], r["prompt_ms"], r["prompt_n"]))
print("model  config     p2k tok/s (ms, n)              p8k tok/s (ms, n)")
for (model, cfg), d in sorted(rows.items()):
    cells = []
    for kind in ("p2k", "p8k"):
        xs = d.get(kind, [])
        if xs:
            cells.append(f"{sum(x[0] for x in xs)/len(xs):7.1f} ({sum(x[1] for x in xs)/len(xs):8.0f} ms, {xs[0][2]}, {len(xs)} req)")
        else:
            cells.append(f"{'-':>30s}")
    print(f"{model:6s} {cfg:9s} " + "  ".join(cells))
for f in sorted(glob.glob(os.path.join(out, "prof", "*", "pseg.txt"))):
    print(f"\n# {f}")
    show = False
    for line in open(f):
        if line.startswith("== "):
            show = "piece" not in line
            if show: print(line.rstrip())
        elif show and ("H2D" in line or "D2D" in line or "host blocked" in line):
            print(line.rstrip())
