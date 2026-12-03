#!/usr/bin/env python3
"""profcount.py RUN.CSV NTOK [MARKER]: per generated token (graphs cut as in b3/profstat.py), dispatches and GPU time
per kernel name, sorted by dispatch count; the kernel names shortened to their template head."""
import csv, sys, collections, re
f, ntok = sys.argv[1], int(sys.argv[2])
marker = sys.argv[3] if len(sys.argv) > 3 else "softcap_f32"
rows = []
for r in csv.DictReader(open(f)):
    try: rows.append((int(r["BeginNs"]), int(r["EndNs"]), r["KernelName"]))
    except (KeyError, ValueError): pass
rows.sort()
ends = [i for i, r in enumerate(rows) if r[2].startswith(marker)]
graphs = [rows[a + 1:b + 1] for a, b in zip(ends, ends[1:])][-ntok:]
n = len(graphs)
cnt = collections.Counter(); tm = collections.Counter()
for g in graphs:
    for b, e, k in g:
        k = re.sub(r'\(.*', '', k)[:70]
        cnt[k] += 1; tm[k] += e - b
tot = sum(cnt.values()) / n
print(f"{n} tokens, {tot:.0f} dispatches per token")
for k, c in cnt.most_common(40):
    print(f"  {c/n:7.1f} disp  {tm[k]/n/1e6:7.3f} ms  {k}")
