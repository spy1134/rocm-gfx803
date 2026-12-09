#!/usr/bin/env python3
"""Compare two tdump files: per tensor and position, relative L2 difference, max abs difference, norms.
dumpcmp.py A.bin B.bin [--names regex] [--pos p1,p2]"""
import re, struct, sys, argparse
import numpy as np

from dumpcmp_load import load

ap = argparse.ArgumentParser()
ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--names", default="."); ap.add_argument("--pos")
a = ap.parse_args()
A, B = load(a.a), load(a.b)
poss = sorted({p for _, p in A}) if not a.pos else [int(x) for x in a.pos.split(",")]
rx = re.compile(a.names)

def layer(name):
    m = re.search(r"-(\d+)$", name); return int(m.group(1)) if m else 999

names = sorted({n for n, _ in A if rx.search(n)}, key=lambda n: (layer(n), n))
print("rel L2 difference ||A-B||/||A|| per position (columns); last line of each block: |A| max")
print(f"{'tensor':24s} " + " ".join(f"{p:>8d}" for p in poss))
for n in names:
    row = []
    for p in poss:
        x, y = A.get((n, p)), B.get((n, p))
        if x is None or y is None or x.shape != y.shape:
            row.append("       -"); continue
        if n == "logits":
            lx = x - (x.max() + np.log(np.exp(x - x.max()).sum()))
            ly = y - (y.max() + np.log(np.exp(y - y.max()).sum()))
            row.append(f"{np.sum(np.exp(lx) * (lx - ly)):8.4f}")
        else:
            row.append(f"{np.linalg.norm(x - y) / max(np.linalg.norm(x), 1e-30):8.4f}")
    print(f"{n:24s} " + " ".join(row))
for n in [x for x in names if x.startswith("l_out")][:0]:
    pass
