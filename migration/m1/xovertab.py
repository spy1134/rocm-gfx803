#!/usr/bin/env python3
"""xovertab.py XOVER_LOG: ms per call of the crossover set, prompt kernel (min_rows 1) against the tile kernel
(min_rows 1000000), mean of the rounds, with the kernels' current min_rows bound marked."""
import re, sys, collections
d = collections.defaultdict(list); mode = None
for l in open(sys.argv[1]):
    m = re.match(r'== round \d+ min_rows (\d+)', l)
    if m: mode = 'prompt' if m.group(1) == '1' else 'tile'; continue
    m = re.search(r'hsk=(\d+),.*nr23=\[(\d+),1\],kv=\d+,nb=(\d+),.*?([\d.]+) us/run', l)
    if m and mode: d[(int(m.group(1)), int(m.group(2)), int(m.group(3)), mode)].append(float(m.group(4)))
def bound(hs, nr2):
    th = 1
    while th < 8 and nr2 % (2*th) == 0: th *= 2
    if hs == 256: return 1 if th == 1 else 24 if th == 2 else 32
    if hs >= 96: return 24 if th == 1 else (8 if hs == 96 else 64)
    return 48*th
for hs in (64, 128, 256):
    for nr2 in (1, 2, 4, 8):
        b = bound(hs, nr2); row = []
        for nb in (4, 8, 16, 24, 32, 48, 64, 96, 128, 256):
            p = d.get((hs, nr2, nb, 'prompt')); t = d.get((hs, nr2, nb, 'tile'))
            if not p or not t: continue
            p = sum(p)/len(p)/1000; t = sum(t)/len(t)/1000
            win = 'P' if p < t*0.97 else 'T' if t < p*0.97 else '='
            row.append(f"{nb}{'*' if nb >= b else ''}:{p:.2f}/{t:.2f}{win}")
        print(f"hs {hs:3d} gqa {nr2} bound {b:3d} | " + "  ".join(row))
