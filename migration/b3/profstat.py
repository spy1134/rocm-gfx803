#!/usr/bin/env python3
"""profstat.py RUN.CSV NTOK [MARKER]: from rocprof's per-dispatch trace, per generated token (the last NTOK graph
evaluations; a graph ends with the kernel MARKER, by default softcap_f32, Gemma 4's final logit softcap, which runs
once per graph): wall time from the previous graph's last dispatch to this one's, GPU busy time (the union of the dispatch intervals), gaps, dispatch count, and the kernels with the most
time per token."""
import csv, sys, collections
f, ntok = sys.argv[1], int(sys.argv[2])
marker = sys.argv[3] if len(sys.argv) > 3 else "softcap_f32"
rows = []
for r in csv.DictReader(open(f)):
    try:
        rows.append((int(r["BeginNs"]), int(r["EndNs"]), r["KernelName"]))
    except (KeyError, ValueError):
        pass
rows.sort()
ends = [i for i, r in enumerate(rows) if r[2].startswith(marker)]
graphs = [rows[a + 1:b + 1] for a, b in zip(ends, ends[1:])]
gen = graphs[-ntok:]
walls, busys, ndisp = [], [], []
for g in gen:
    t0, t1 = g[0][0], g[-1][1]
    busy, cur_s, cur_e = 0, None, None
    for b, e, _ in g:
        if cur_e is None or b > cur_e:
            if cur_e is not None:
                busy += cur_e - cur_s
            cur_s, cur_e = b, e
        else:
            cur_e = max(cur_e, e)
    busy += cur_e - cur_s
    walls.append(t1 - t0); busys.append(busy); ndisp.append(len(g))
n = len(walls)
if n == 0:
    print("no graphs found"); sys.exit(1)
w = sum(walls) / n / 1e6; b = sum(busys) / n / 1e6
print(f"graphs {len(graphs)}, generation graphs used {n}: per token wall {w:.2f} ms (first to last dispatch), GPU busy {b:.2f} ms, "
      f"gaps {w-b:.2f} ms, dispatches {sum(ndisp)/n:.0f}")
per = collections.Counter()
for g in gen:
    for bb, e, k in g:
        per[k.split("(")[0][:60]] += (e - bb)
print("top kernels per token (ms):")
for k, v in per.most_common(10):
    print(f"  {v/n/1e6:7.3f}  {k}")
