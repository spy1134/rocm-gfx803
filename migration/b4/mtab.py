#!/usr/bin/env python3
"""mtab.py LOG: llama-bench results per library of a multi.sh step log, with the load averages before/after."""
import re, sys
lib, res, lb = None, [], ''
for line in open(sys.argv[1], errors='replace'):
    m = re.match(r"=== LIB (\S+) load before (\S+)", line)
    if m:
        lib, res, lb = m.group(1), [], m.group(2); continue
    m = re.match(r"=== LIB (\S+) rc (\d+) load after (\S+)", line)
    if m:
        print(f"{lib:8s} rc={m.group(2)} load {lb}/{m.group(3)}  " + "; ".join(res)); continue
    m = re.search(r"\|\s+((?:pp|tg)\d+(?: @ d\d+)?)\s+\|\s+([0-9.]+) ± ([0-9.]+)", line)
    if m:
        res.append(f"{m.group(1)} {m.group(2)}±{m.group(3)}")
