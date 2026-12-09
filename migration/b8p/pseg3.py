#!/usr/bin/env python3
"""pseg3.py DIR [--gap S] [--min S]: per request window of a rocprofv3 CSV trace (run_kernel_trace.csv,
run_memory_copy_trace.csv, run_hip_api_trace.csv): wall, kernel time (union), host-to-device copy time (union), the
part of it with no kernel running (exposed), device-to-device and device-to-host copy time, the copies per stream,
host time in hipStreamSynchronize / hipEventSynchronize / hipMemcpyAsync, and the windows' ubatch pieces
(cut at >= 20 ms with no kernel and no copy). Windows = activity separated by more than --gap s of idle."""
import argparse, collections, csv

ap = argparse.ArgumentParser()
ap.add_argument("dir"); ap.add_argument("--gap", type=float, default=1.5); ap.add_argument("--min", type=float, default=1.0)
a = ap.parse_args()
K = [(int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Kernel_Name"], r.get("Queue_Id"))
     for r in csv.DictReader(open(f"{a.dir}/run_kernel_trace.csv"))]
C = [(int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Direction"].replace("MEMORY_COPY_", ""), r.get("Stream_Id"))
     for r in csv.DictReader(open(f"{a.dir}/run_memory_copy_trace.csv"))]
H = [(int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Function"], r["Thread_Id"])
     for r in csv.DictReader(open(f"{a.dir}/run_hip_api_trace.csv"))]
K.sort(); C.sort(); H.sort()

def union(iv):
    t = 0; cb = ce = None
    for b, e in sorted(iv):
        if ce is None or b > ce:
            if ce is not None: t += ce - cb
            cb, ce = b, e
        else: ce = max(ce, e)
    if ce is not None: t += ce - cb
    return t

def clip(iv, b0, e0):
    return [(max(b, b0), min(e, e0)) for b, e in iv if e > b0 and b < e0]

act = sorted([(b, e) for b, e, *_ in K] + [(b, e) for b, e, *_ in C])
wins, cur = [], None
for b, e in act:
    if cur and b - cur[1] > a.gap * 1e9:
        wins.append(cur); cur = None
    cur = [b, e] if cur is None else [cur[0], max(cur[1], e)]
if cur: wins.append(cur)
wins = [w for w in wins if (w[1] - w[0]) / 1e9 >= a.min]

def report(name, b0, e0, detail):
    kiv = clip([(b, e) for b, e, *_ in K], b0, e0)
    h2d = clip([(b, e) for b, e, d, _ in C if d == "HOST_TO_DEVICE"], b0, e0)
    d2d = clip([(b, e) for b, e, d, _ in C if d == "DEVICE_TO_DEVICE"], b0, e0)
    d2h = clip([(b, e) for b, e, d, _ in C if d == "DEVICE_TO_HOST"], b0, e0)
    blit = clip([(b, e) for b, e, n, _ in K if "rocclr_copy" in n or "rocclr_fill" in n], b0, e0)
    kern = union(kiv) / 1e9
    exposed = (union(kiv + h2d) - union(kiv)) / 1e9
    idle = (e0 - b0) / 1e9 - union(kiv + h2d + d2d + d2h) / 1e9
    print(f"== {name}: wall {(e0-b0)/1e9:.3f} s, kernels {kern:.3f} s ({len(kiv)} dispatches, of them CLR copy/fill "
          f"kernels {len(blit)} = {union(blit)/1e9:.3f} s), device idle {idle:.3f} s")
    print(f"   H2D {union(h2d)/1e9:.3f} s in {len(h2d)} copies (sum of copy durations {sum(e-b for b,e in h2d)/1e9:.3f} s), "
          f"exposed (no kernel running) {exposed:.3f} s; D2D {union(d2d)/1e9:.3f} s ({len(d2d)}); D2H {union(d2h)/1e9:.3f} s "
          f"({len(d2h)})")
    if not detail: return
    st = collections.Counter(); stt = collections.Counter()
    for b, e, d, s in C:
        if b0 <= b < e0: st[(d, s)] += 1; stt[(d, s)] += e - b
    print("   copies by (direction, stream): " + ", ".join(f"{d}/{s} {n} ({stt[(d, s)]/1e9:.3f} s)" for (d, s), n in st.most_common()))
    hb = collections.Counter(); hn = collections.Counter(); ht = collections.defaultdict(collections.Counter)
    for b, e, f, t in H:
        if b0 <= b < e0 and (f.startswith("hipMemcpy") or "Synchronize" in f or "Event" in f or "Wait" in f):
            hb[f] += e - b; hn[f] += 1; ht[f][t] += e - b
    for f, v in hb.most_common(8):
        th = ", ".join(f"tid {t} {x/1e9:.3f}" for t, x in ht[f].most_common(3))
        print(f"   host {f:28s} {v/1e9:7.3f} s in {hn[f]:6d} calls ({th})")
    q = collections.Counter(); qt = collections.Counter()
    for b, e, n, qid in K:
        if b0 <= b < e0: q[qid] += 1; qt[qid] += e - b
    print("   kernels by queue: " + ", ".join(f"q{k} {n} ({qt[k]/1e9:.3f} s)" for k, n in q.most_common()))

for i, (b0, e0) in enumerate(wins):
    report(f"window {i}", b0, e0 + 1, True)
    acts = sorted([x for x in act if b0 <= x[0] <= e0])
    pieces, cur = [], None
    for b, e in acts:
        if cur and b - cur[1] > 2e7: pieces.append(cur); cur = None
        cur = [b, e] if cur is None else [cur[0], max(cur[1], e)]
    if cur: pieces.append(cur)
    for j, (pb, pe) in enumerate(pieces):
        if (pe - pb) / 1e9 > 0.2: report(f"window {i} piece {j}", pb, pe + 1, False)
