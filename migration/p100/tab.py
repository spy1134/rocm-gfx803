#!/usr/bin/env python3
"""tab.py DIR: us per run for every case of p100/run.sh's perf logs, cur (mean of perf-cur-1/2) against narrow
(mean of perf-narrow-1/2), with each side's round-to-round spread."""
import re, sys, os
d = sys.argv[1]
def load(f):
    out = {}
    for line in open(f, errors="replace"):
        line = re.sub(r"\x1b\[[0-9;]*m", "", line)
        m = re.match(r"\s*(MUL_MAT(?:_ID)?\(.*?\)):\s.*?([\d.]+) us/run", line)
        if m: out[m.group(1)] = float(m.group(2))
    return out
r = {k: load(os.path.join(d, f"perf-{k}.log")) for k in ("cur-1", "cur-2", "narrow-1", "narrow-2")}
def short(c):
    t = re.search(r"type_a=(\w+)", c).group(1)
    if c.startswith("MUL_MAT_ID"):
        m, n, k = (re.search(rf"\b{x}=(\d+)", c).group(1) for x in "mnk")
        return f"{t} ID {m}x{k} n={n}"
    m, n, k = (re.search(rf"\b{x}=(\d+)", c).group(1) for x in "mnk")
    return f"{t} {m}x{k} n={n}"
print(f"{'case':30s} {'cur us':>10s} {'spr':>5s} {'narrow us':>10s} {'spr':>5s} {'narrow/cur':>10s}")
for c in r["cur-1"]:
    if not all(c in r[k] for k in r): continue
    a = (r["cur-1"][c] + r["cur-2"][c]) / 2; b = (r["narrow-1"][c] + r["narrow-2"][c]) / 2
    sa = abs(r["cur-1"][c] - r["cur-2"][c]) / a * 100; sb = abs(r["narrow-1"][c] - r["narrow-2"][c]) / b * 100
    print(f"{short(c):30s} {a:10.1f} {sa:4.1f}% {b:10.1f} {sb:4.1f}% {b / a:9.3f}")
