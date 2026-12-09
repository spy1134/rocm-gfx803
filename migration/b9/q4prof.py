#!/usr/bin/env python3
"""q4prof.py KERNEL_TRACE.CSV: split a rocprofv3 kernel trace at idle gaps over 3 s (q4prof.sh pauses 5 s between
requests); for the last two segments (prompt, generation) print wall time, GPU busy time, dispatch count and the
kernels with the most time (template arguments folded into the name stem)."""
import csv, sys, collections, re
rows = []
for r in csv.DictReader(open(sys.argv[1])):
    try: rows.append((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Kernel_Name"]))
    except (KeyError, ValueError): pass
rows.sort()
segs, cur = [], [rows[0]]
for a, b in zip(rows, rows[1:]):
    if b[0] - max(a[1], cur[-1][1]) > 3e9: segs.append(cur); cur = []
    cur.append(b)
segs.append(cur)
def stem(n):
    n = re.sub(r"^void ", "", n); m = re.match(r"([A-Za-z0-9_:]+)(<[^(]*)?", n)
    return (m.group(1) + (m.group(2) or "")[:70]) if m else n[:90]
for name, g in zip(("prompt (pp1)", "generation (gen 300)"), segs[-2:]):
    wall = (g[-1][1] - g[0][0]) / 1e6; busy = 0; s = e = None
    for b, x, _ in g:
        if e is None or b > e:
            if e is not None: busy += e - s
            s, e = b, x
        else: e = max(e, x)
    busy = (busy + e - s) / 1e6
    t = collections.defaultdict(lambda: [0, 0])
    for b, x, n in g: t[stem(n)][0] += (x - b) / 1e6; t[stem(n)][1] += 1
    print(f"== {name}: wall {wall:.0f} ms, GPU busy {busy:.0f} ms, {len(g)} dispatches")
    for k, (ms, c) in sorted(t.items(), key=lambda kv: -kv[1][0])[:22]:
        print(f"  {ms:9.1f} ms {100*ms/busy:5.1f}% {c:7d}x  {k}")
