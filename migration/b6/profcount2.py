#!/usr/bin/env python3
"""profcount2.py RUN.CSV NLAYERS_WITH_TOPK [FRACTION]: per generated token, dispatches and GPU time per kernel name,
over the last FRACTION (default 0.5) of the trace, where only generation runs; tokens counted as topk_moe calls /
NLAYERS_WITH_TOPK (one router top-k per MoE layer per token)."""
import csv, sys, collections, re
f, nl = sys.argv[1], int(sys.argv[2]); frac = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
rows = []
for r in csv.DictReader(open(f)):
    try: rows.append((int(r["BeginNs"]), int(r["EndNs"]), r["KernelName"]))
    except (KeyError, ValueError): pass
rows.sort(); rows = rows[int(len(rows)*(1-frac)):]
cnt = collections.Counter(); tm = collections.Counter()
for b, e, k in rows:
    k = re.sub(r'\(.*', '', k)[:70]; cnt[k] += 1; tm[k] += e - b
ntok = sum(v for k, v in cnt.items() if k.startswith("void topk_moe")) / nl
wall = (rows[-1][1] - rows[0][0]) / ntok / 1e6
busy = sum(tm.values()) / ntok / 1e6
print(f"{ntok:.1f} tokens: {sum(cnt.values())/ntok:.0f} dispatches, wall {wall:.2f} ms, kernel time {busy:.2f} ms per token")
for k, c in cnt.most_common(45):
    print(f"  {c/ntok:7.1f} disp  {tm[k]/ntok/1e6:7.3f} ms  {k}")
