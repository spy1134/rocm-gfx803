#!/usr/bin/env python3
"""profmmvq.py RUN.CSV NTOK [MARKER]: per generated token, dispatches and time of each mul_mat_vec_q instance (full
template arguments), graphs cut as in b3/profstat.py."""
import csv, sys, collections, re
f, ntok = sys.argv[1], int(sys.argv[2]); marker = sys.argv[3] if len(sys.argv) > 3 else "softcap_f32"
rows = []
for r in csv.DictReader(open(f)):
    try: rows.append((int(r["BeginNs"]), int(r["EndNs"]), r["KernelName"]))
    except (KeyError, ValueError): pass
rows.sort()
ends = [i for i, r in enumerate(rows) if r[2].startswith(marker)]
graphs = [rows[a + 1:b + 1] for a, b in zip(ends, ends[1:])][-ntok:]
n = len(graphs); cnt = collections.Counter(); tm = collections.Counter()
for g in graphs:
    for b, e, k in g:
        if 'mul_mat_vec' in k:
            k = re.sub(r'>\(.*', '>', k)[:150]; cnt[k] += 1; tm[k] += e - b
for k, v in tm.most_common(20):
    print(f"  {cnt[k]/n:6.1f} disp {v/n/1e6:7.3f} ms  {v/cnt[k]/1e3:7.1f} us/call  {k}")
