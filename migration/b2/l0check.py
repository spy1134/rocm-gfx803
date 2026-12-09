#!/usr/bin/env python3
"""Gemma 4 26B-A4B layer 0 at one position, computed in float64 from the dequantized weights, against tdump files.
l0check.py GGUF REF.bin CHUNK POS DUMP.bin [DUMP2.bin ...]
Layer 0 needs only the token embeddings, so this value is exact up to float64 rounding (no 8-bit activations,
no f16 cache). Prints, per dumped tensor, the relative L2 error of every dump against it."""
import struct, sys
import numpy as np
sys.path.insert(0, "$REPO/workspace/scratch/rocm10/b2/src/gguf-py")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from gguf import GGUFReader
from gguf.quants import dequantize
from dumpcmp_load import load

gg, ref, C, P = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
rd = GGUFReader(gg)
T = {t.name: t for t in rd.tensors}
W = lambda n: dequantize(T[n].data, T[n].tensor_type).astype(np.float64)
def rows(n, idx):
    t = T[n]
    return dequantize(t.data[idx], t.tensor_type).astype(np.float64)

f = open(ref, "rb"); f.read(8); n_ctx, = struct.unpack("<I", f.read(4)); nvoc, nch = struct.unpack("<ii", f.read(8))
toks = np.frombuffer(f.read(4 * n_ctx * nch), dtype=np.int32)[C * n_ctx:(C + 1) * n_ctx].copy()
toks[0] = 2  # BOS, as llama-perplexity sets it

eps, n_embd, hd, nh, nkv, swa, base = 1e-6, 2816, 256, 16, 8, 1024, 10000.0
rms = lambda x, w=None: (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * (1 if w is None else w)
gelu = lambda x: 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))
def rope(x, pos):  # NEOX: pairs (i, i + d/2)
    half = x.shape[-1] // 2
    th = pos[:, None] * base ** (-np.arange(half) * 2.0 / x.shape[-1])
    c, s = np.cos(th)[:, None, :], np.sin(th)[:, None, :]
    a, b = x[..., :half], x[..., half:]
    return np.concatenate([a * c - b * s, a * s + b * c], axis=-1)

keys = np.arange(max(0, P - swa + 1), P + 1)
x0 = rows("token_embd.weight", toks[keys]) * np.sqrt(n_embd)     # [nk, n_embd]
h = rms(x0, W("blk.0.attn_norm.weight"))
K = (h @ W("blk.0.attn_k.weight").T).reshape(len(keys), nkv, hd)
V = (h @ W("blk.0.attn_v.weight").T).reshape(len(keys), nkv, hd)
Q = (h[-1:] @ W("blk.0.attn_q.weight").T).reshape(1, nh, hd)
Q = rope(rms(Q, W("blk.0.attn_q_norm.weight")), np.array([P], float))
K = rope(rms(K, W("blk.0.attn_k_norm.weight")), keys.astype(float))
V = rms(V)
kqv = np.zeros((nh, hd))
for hh in range(nh):
    s = K[:, hh // (nh // nkv)] @ Q[0, hh]
    p = np.exp(s - s.max()); p /= p.sum()
    kqv[hh] = p @ V[:, hh // (nh // nkv)]
kqv = kqv.reshape(-1)
attn = W("blk.0.attn_output.weight") @ kqv
apn = rms(attn, W("blk.0.post_attention_norm.weight"))
ao = apn + x0[-1]
m = rms(ao, W("blk.0.ffn_norm.weight"))
mlp = W("blk.0.ffn_down.weight") @ (gelu(W("blk.0.ffn_gate.weight") @ m) * (W("blk.0.ffn_up.weight") @ m))
mlp = rms(mlp, W("blk.0.post_ffw_norm_1.weight"))
tmp = rms(ao) / np.sqrt(n_embd) * W("blk.0.ffn_gate_inp.scale")
logits = W("blk.0.ffn_gate_inp.weight") @ tmp
sel = np.argsort(-logits)[:8]; pr = np.exp(logits - logits.max()); pr /= pr.sum(); wsel = pr[sel] / pr[sel].sum()
hm = rms(ao, W("blk.0.pre_ffw_norm_2.weight")); ds = W("blk.0.ffn_down_exps.scale"); out = np.zeros(n_embd)
for e, we in zip(sel, wsel):
    gu = rows("blk.0.ffn_gate_up_exps.weight", e) @ hm
    out += (rows("blk.0.ffn_down_exps.weight", e) @ (gelu(gu[:704]) * gu[704:])) * ds[e] * we
moe = rms(out, W("blk.0.post_ffw_norm_2.weight"))
lo = (rms(mlp + moe, W("blk.0.post_ffw_norm.weight")) + ao) * W("blk.0.layer_output_scale.weight")[0]
exact = {"kqv_out-0": kqv, "attn_post_norm-0": apn, "attn_out-0": ao, "ffn_mlp-0": mlp,
         "ffn_moe_logits-0": logits, "ffn_moe-0": moe, "l_out-0": lo}
print(f"chunk {C} pos {P} token {toks[P]}: relative L2 error against the float64 value")
for path in sys.argv[5:]:
    d = load(path)
    print(f"  {path.rsplit('/', 1)[-1]:16s} " + "  ".join(
        f"{k}: {np.linalg.norm(d[(k, P)] - v) / np.linalg.norm(v):.5f}" for k, v in exact.items() if (k, P) in d))
