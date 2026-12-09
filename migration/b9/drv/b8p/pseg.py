#!/usr/bin/env python3
"""pseg.py run.db [--marks FILE] [--min S] [--gap S] [--ubatch]: where the device time of each request in a rocprof
trace goes (legacy rocprof with --hip-trace, as in the 6.4.4 and b12734 images).

Windows: with --marks, one per line of FILE ("label begin_ns end_ns", CLOCK_MONOTONIC of the host, written by
pp.py); otherwise the trace is cut at more than --gap seconds (default 0.3) of device idle and windows shorter than
--min seconds (default 0.5) are dropped. --ubatch also cuts each window at >= 20 ms of device idle and prints one line
per piece (a prompt's ubatches are separated by such a gap on both stacks).

Per window: wall time; kernel time (union of kernel intervals, barrier packets excluded: on gfx803 their recorded
times are not device time); host-to-device copy time (union) and the part of it during which no kernel runs (the
copies the device waits for); device-to-device and device-to-host copy time; device idle (neither); bytes copied
host-to-device and device-to-device from the HIP API records; host time blocked in hipStreamSynchronize /
hipEventSynchronize; kernel time by class and the top kernels."""
import argparse, collections, re, sqlite3

ap = argparse.ArgumentParser()
ap.add_argument("db"); ap.add_argument("--marks"); ap.add_argument("--min", type=float, default=0.5)
ap.add_argument("--gap", type=float, default=0.3); ap.add_argument("--ubatch", action="store_true")
ap.add_argument("--top", type=int, default=18)
a = ap.parse_args()
c = sqlite3.connect(a.db)
ops = [o for o in c.execute("select BeginNs, EndNs, Name from OPS order by BeginNs") if 'barrier' not in o[2]]
def q(sql):
    try: return c.execute(sql).fetchall()
    except sqlite3.OperationalError: return []
cps = q("select BeginNs, EndNs, Name from COPY order by BeginNs")
hip = q("select BeginNs, EndNs, Name, args from HIP where Name in ('hipMemcpyAsync','hipMemcpy','hipStreamSynchronize',"
        "'hipEventSynchronize','hipDeviceSynchronize','hipMemcpy2DAsync') order by BeginNs")

RULES = [('mmid_f32_gemm', 'MoE grouped f32 GEMM (118/148)'), ('mul_mat_q', 'mmq'), ('mul_mat_vec', 'mat-vec'),
         ('gfx803_w', 'dense f32 GEMM (shim)'), ('sgemm', 'dense f32 GEMM (shim)'), ('Cijk', 'tensile GEMM'),
         ('flash_attn', 'attention'), ('fattn', 'attention'), ('soft_max', 'softmax'),
         ('dequantize', 'dequant/convert'), ('convert', 'dequant/convert'), ('quantize', 'quantize q8_1'),
         ('k_get_rows', 'get_rows'), ('mm_ids_helper', 'MoE ids/gather'), ('mmid', 'MoE ids/gather'),
         ('gather', 'MoE ids/gather'), ('moe', 'MoE misc'), ('argsort', 'topk/argsort'), ('top_k', 'topk/argsort'),
         ('gated_delta', 'deltanet'), ('gdn', 'deltanet'), ('ssm_conv', 'deltanet'), ('rms_norm', 'norm'),
         ('l2_norm', 'norm'), ('norm', 'norm'), ('rope', 'rope'), ('cpy', 'copy kernels'), ('concat', 'copy kernels'),
         ('fwht', 'hadamard'), ('k_bin_bcast', 'elementwise'), ('unary', 'elementwise'), ('silu', 'elementwise'),
         ('gelu', 'elementwise'), ('swiglu', 'elementwise'), ('geglu', 'elementwise'), ('scale', 'elementwise')]
def cls(n):
    l = n.lower()
    for k, v in RULES:
        if k.lower() in l: return v
    return 'other'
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

def cut(lst, gap_ns):
    segs, cur, end = [], [], None
    for o in lst:
        if cur and o[0] - end > gap_ns: segs.append(cur); cur = []
        if not cur: end = o[1]
        cur.append(o); end = max(end, o[1])
    if cur: segs.append(cur)
    return segs

wins = []
if a.marks:
    for line in open(a.marks):
        p = line.split()
        if len(p) >= 3: wins.append((p[0], int(p[1]), int(p[2])))
    if not any(b0 <= o[0] < e0 for _, b0, e0 in wins for o in ops[::max(1, len(ops) // 2000)]):
        # the trace's clock is not the host's CLOCK_MONOTONIC: name the long idle-separated windows in request order
        print(f"note: no kernel inside the marks' times; windows cut at {a.gap} s of idle instead, named in order")
        names = [w[0] for w in wins]; wins = []
        long_ = [s for s in cut(ops, a.gap * 1e9) if (max(o[1] for o in s) - s[0][0]) / 1e9 >= a.min]
        for i, s in enumerate(long_):
            wins.append((names[i] if len(long_) == len(names) else f"window{i}", s[0][0], max(o[1] for o in s) + 1))
else:
    for i, s in enumerate(cut(ops, a.gap * 1e9)):
        b0, e0 = s[0][0], max(o[1] for o in s)
        if (e0 - b0) / 1e9 >= a.min: wins.append((f"window{i}", b0, e0 + 1))

def report(label, b0, e0, detail=True):
    s = [o for o in ops if b0 <= o[0] < e0]
    if not s: print(f"\n== {label}: no kernels"); return
    b0 = min(b0, s[0][0]) if not a.marks else b0
    kb, ke = s[0][0], max(o[1] for o in s)
    wall = (ke - kb) / 1e9
    kiv = [(o[0], o[1]) for o in s]
    cw = [(b, e, n) for b, e, n in cps if e > kb and b < ke]
    h2d = clip([(b, e) for b, e, n in cw if n == 'CopyHostToDevice'], kb, ke)
    d2d = clip([(b, e) for b, e, n in cw if 'DeviceToDevice' in n], kb, ke)
    d2h = clip([(b, e) for b, e, n in cw if n == 'CopyDeviceToHost'], kb, ke)
    busy = union(kiv) / 1e9
    allb = union(kiv + h2d + d2d + d2h) / 1e9
    h2d_only = (union(kiv + h2d) - union(kiv)) / 1e9
    hb = collections.Counter(); hn = collections.Counter()
    for b, e, n, args in hip:
        if e < kb or b > ke: continue
        if n.startswith('hipMemcpy'):
            m = re.search(r'sizeBytes\((\d+)\).*kind\((\d)\)', args or '')
            if m: hb[m.group(2)] += int(m.group(1)); hn[m.group(2)] += 1
        else:
            hb[n] += e - b; hn[n] += 1
    print(f"\n== {label}: wall {wall:.3f} s (first kernel to last), kernels {busy:.3f} s ({len(s)} dispatches), "
          f"device idle {wall - allb:.3f} s")
    print(f"   H2D {union(h2d)/1e9:.3f} s, of it with no kernel running {h2d_only:.3f} s; "
          f"{hb['1']/2**30:.2f} GiB in {hn['1']} calls"
          + (f" ({hb['1']/2**30/(union(h2d)/1e9):.1f} GiB/s while copying)" if h2d else ""))
    print(f"   D2D {union(d2d)/1e9:.3f} s, {hb['3']/2**30:.2f} GiB in {hn['3']} calls; D2H {union(d2h)/1e9:.3f} s ({hn['2']} calls)")
    print(f"   host blocked: hipStreamSynchronize {hb['hipStreamSynchronize']/1e9:.3f} s ({hn['hipStreamSynchronize']}), "
          f"hipEventSynchronize {hb['hipEventSynchronize']/1e9:.3f} s ({hn['hipEventSynchronize']})")
    if not detail: return
    by = collections.Counter(); byn = collections.Counter(); cnt = collections.Counter()
    for b, e, n in s:
        by[cls(n)] += e - b
        nn = re.sub(r'\(.*', '', re.sub(r'^void ', '', n))[:110]; byn[nn] += e - b; cnt[nn] += 1
    tot = sum(by.values()) / 1e9
    for k, v in by.most_common(): print(f"   {k:32s} {v/1e9:8.3f} s {100*v/1e9/tot:5.1f}%")
    print("   top kernels:")
    for k, v in byn.most_common(a.top): print(f"     {v/1e9:8.3f} s x{cnt[k]:6d}  {k}")
    if a.ubatch:
        for j, u in enumerate(cut(s, 2e7)):
            report(f"{label} piece {j}", u[0][0], max(o[1] for o in u) + 1, detail=False)

for label, b0, e0 in wins:
    report(label, b0, e0)
