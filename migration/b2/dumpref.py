#!/usr/bin/env python3
"""KL divergence of tdump logits against a llama-perplexity log-probability file at the dumped positions.
dumpref.py DUMP.bin REF.bin CHUNK"""
import sys, struct, numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from dumpcmp_load import load
d = load(sys.argv[1]); ref = sys.argv[2]; c = int(sys.argv[3])
f = open(ref, "rb"); f.read(8); n_ctx, = struct.unpack("<I", f.read(4)); nvoc, nch = struct.unpack("<ii", f.read(8))
off = 20 + 4 * n_ctx * nch; nv = 2 * ((nvoc + 1) // 2) + 4; first = n_ctx // 2; nt = n_ctx - 1 - first
m = np.memmap(ref, dtype=np.uint16, mode="r", offset=off)
for (n, p), x in sorted(d.items(), key=lambda k: k[0][1]):
    if n != "logits": continue
    r = c * nt + (p - first); rec = m[r * nv:(r + 1) * nv]
    sc, mn = rec[:4].copy().view(np.float32); lb = mn + sc * rec[4:4 + nvoc].astype(np.float64)
    lb -= lb.max() + np.log(np.exp(lb - lb.max()).sum())
    lx = x - (x.max() + np.log(np.exp(x - x.max()).sum()))
    print(p, f"KLD(ref||dump) {np.sum(np.exp(lb) * (lb - lx)):.5f}")
