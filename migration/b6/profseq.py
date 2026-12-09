#!/usr/bin/env python3
"""profseq.py RUN.CSV [MARKER] [FROM] [N]: the dispatch sequence of the last full generation graph (graphs cut at
MARKER as in b3/profstat.py), entries FROM..FROM+N, with the gap before each dispatch and its duration in us."""
import csv, sys, re
f = sys.argv[1]; marker = sys.argv[2] if len(sys.argv) > 2 else "softcap_f32"
a = int(sys.argv[3]) if len(sys.argv) > 3 else 0; n = int(sys.argv[4]) if len(sys.argv) > 4 else 120
rows = []
for r in csv.DictReader(open(f)):
    try: rows.append((int(r["BeginNs"]), int(r["EndNs"]), r["KernelName"]))
    except (KeyError, ValueError): pass
rows.sort()
ends = [i for i, r in enumerate(rows) if r[2].startswith(marker)]
g = rows[ends[-2] + 1:ends[-1] + 1]
print(f"graph of {len(g)} dispatches")
prev = g[0][0]
for i, (b, e, k) in enumerate(g[a:a + n], a):
    print(f"{i:5d} gap {(b - prev)/1e3:8.1f} dur {(e - b)/1e3:7.1f}  {re.sub(r'[(].*', '', k)[:90]}")
    prev = e
