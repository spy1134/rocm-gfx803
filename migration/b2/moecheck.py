#!/usr/bin/env python3
"""Recompute one Gemma 4 MoE block in float64 from a dumped attn_out and compare with the dumped results.
moecheck.py GGUF LAYER POS DUMP.bin [DUMP2.bin ...]
For every dump: router logits, selected experts and ffn_moe (after post_ffw_norm_2) recomputed from that dump's
own attn_out-LAYER, against that dump's ffn_moe_logits and ffn_moe; plus the raw MoE output norm."""
import sys
import numpy as np
sys.path.insert(0, "$REPO/workspace/scratch/rocm10/b2/src/gguf-py")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from gguf import GGUFReader
from gguf.quants import dequantize
from dumpcmp_load import load

gg, L, P = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rd = GGUFReader(gg)
T = {t.name: t for t in rd.tensors}
def W(name):
    t = T[name]
    return dequantize(t.data, t.tensor_type).astype(np.float64)
def expert(name, e):  # one expert's matrix of a [k, n, n_expert] tensor, as [n, k]
    t = T[name]
    blocks = t.data[e]
    return dequantize(blocks, t.tensor_type).astype(np.float64)

eps = 1e-6
rms = lambda x, w: x / np.sqrt(np.mean(x * x) + eps) * w
gelu = lambda x: 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))
pre2 = W(f"blk.{L}.pre_ffw_norm_2.weight"); post2 = W(f"blk.{L}.post_ffw_norm_2.weight")
ginp = W(f"blk.{L}.ffn_gate_inp.weight"); ginp_s = W(f"blk.{L}.ffn_gate_inp.scale")
dscale = W(f"blk.{L}.ffn_down_exps.scale")
n_embd = pre2.shape[0]

for path in sys.argv[4:]:
    d = load(path)
    x = d[(f"attn_out-{L}", P)]
    tmp = x / np.sqrt(np.mean(x * x) + eps) / np.sqrt(n_embd) * ginp_s
    logits = ginp @ tmp
    sel = np.argsort(-logits)[:8]
    pr = np.exp(logits - logits.max()); pr /= pr.sum()
    w = pr[sel] / pr[sel].sum()
    h = rms(x, pre2)
    out = np.zeros(n_embd)
    for e, we in zip(sel, w):
        gu = expert(f"blk.{L}.ffn_gate_up_exps.weight", e) @ h
        n_ff = gu.shape[0] // 2
        a = gelu(gu[:n_ff]) * gu[n_ff:]
        out += (expert(f"blk.{L}.ffn_down_exps.weight", e) @ a) * dscale[e] * we
    moe = rms(out, post2)
    dl, dm = d[(f"ffn_moe_logits-{L}", P)], d[(f"ffn_moe-{L}", P)]
    dsel = np.argsort(-dl)[:8]
    rel = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)
    print(f"{path.rsplit('/',1)[-1]}: |attn_out| {np.linalg.norm(x):.2f} |raw moe| {np.linalg.norm(out):.4f} "
          f"(|h| {np.linalg.norm(h):.2f}); router rel err {rel(dl, logits):.2e}, same experts {set(sel)==set(dsel)}, "
          f"margin 8th-9th {np.sort(logits)[::-1][7]-np.sort(logits)[::-1][8]:.4f}; ffn_moe rel err vs recompute {rel(dm, moe):.4f}")
    np.save(path + f".moe{L}-{P}.npy", moe)
