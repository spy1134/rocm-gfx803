#!/usr/bin/env python3
"""profstat.py RUN.CSV NTOK: from rocprof's per-dispatch trace, per generated token (the last NTOK graph evaluations;
a graph is cut where the trace's first kernel name repeats, the token embedding lookup that starts every graph): wall
time from first to last dispatch, GPU busy time (the union of the dispatch intervals), gaps, dispatch count, and the
kernels with the most time per token."""profstat.py RUN.CSV NTOK: from rocprof's per-dispatch trace, the generation phase (the last NTOK tokens, found as
the last NTOK runs of the dispatch that ends each token: the one with the largest number of calls equal to the
token count is not known in general, so tokens are cut at the get_rows of the token embedding, the first dispatch
of every graph) and per token: wall time, GPU busy time (union of dispatch intervals), gaps."""profstat.py RUN.CSV NTOK: from rocprof's per-dispatch trace, per generated token (the last NTOK graph evaluations;
a graph is cut where the trace's first kernel name repeats, the token embedding lookup that starts every graph): wall
time from first to last dispatch, GPU busy time (the union of the dispatch intervals), gaps, dispatch count, and the
kernels with the most time per token."""
import csv, sys, collections
f, ntok = sys.argv[1], int(sys.argv[2])
rows = []
for r in csv.DictReader(open(f)):
    try:
        rows.append((int(r["BeginNs"]), int(r["EndNs"]), r["KernelName"]))
    except (KeyError, ValueError):
        pass
rows.sort()
# a graph starts with the embedding lookup: the first kernel name of the trace repeats once per graph evaluation
first = rows[0][2] if rows else ""
starts = [i for i, r in enumerate(rows) if r[2] == first]
graphs = [rows[a:b] for a, b in zip(starts, starts[1:] + [len(rows)])]
gen = graphs[-ntok:]
walls, busys, ndisp = [], [], []
for g in gen[1:]:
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
for g in gen[1:]:
    for bb, e, k in g:
        per[k.split("(")[0][:60]] += (e - bb)
print("top kernels per token (ms):")
for k, v in per.most_common(10):
    print(f"  {v/n/1e6:7.3f}  {k}")
