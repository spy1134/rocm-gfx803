#!/usr/bin/env python3
"""lbtab.py LOG...: llama-bench results of each step log (tests and tok/s), with the load averages before/after."""
import re, sys
for p in sys.argv[1:]:
    res, loads = [], []
    for line in open(p, errors='replace'):
        if line.startswith('load before') or line.startswith('load after'):
            loads.append(line.split()[2])
        m = re.search(r"\|\s+((?:pp|tg)\d+(?: @ d\d+)?)\s+\|\s+([0-9.]+) ± ([0-9.]+)", line)
        if m:
            res.append(f"{m.group(1)} {m.group(2)}±{m.group(3)}")
    print(f"{p.split('/')[-1]:28s} " + "; ".join(res) + "   load " + "/".join(loads))
