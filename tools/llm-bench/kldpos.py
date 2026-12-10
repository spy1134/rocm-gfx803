#!/usr/bin/env python3
"""Per-position KL divergence between two llama-perplexity log-probability files.

kldpos.py BASE.bin OTHER.bin [GGUF] [--top N] [--dump FILE.npz]

Both files must hold the same token stream (llama-perplexity --kl-divergence-base output). For every scored
position the script computes KL(base || other), the NLL of the next token under each, and the top token of each;
it prints the N largest positions with their context (detokenized when a GGUF is given; that needs the gguf
package, or llama.cpp's gguf-py directory in GGUF_PY) and the distribution of
the KLD values by the kind of token at and before the position.
"""
import os, sys, struct, argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("base"); ap.add_argument("other"); ap.add_argument("gguf", nargs="?")
ap.add_argument("--top", type=int, default=40); ap.add_argument("--dump")
a = ap.parse_args()

def header(path):
    f = open(path, "rb")
    assert f.read(8) == b"_logits_"
    n_ctx, = struct.unpack("<I", f.read(4))
    n_vocab, n_chunk = struct.unpack("<ii", f.read(8))
    toks = np.frombuffer(f.read(4 * n_ctx * n_chunk), dtype=np.int32)
    return n_ctx, n_vocab, n_chunk, toks, 8 + 4 + 8 + 4 * n_ctx * n_chunk

n_ctx, n_vocab, n_chunk, toks, off = header(a.base)
n2, v2, c2, toks2, off2 = header(a.other)
assert (n_ctx, n_vocab) == (n2, v2), "files differ in n_ctx or n_vocab"
n_chunk = min(n_chunk, c2)
if not np.array_equal(toks[: n_ctx * n_chunk], toks2[: n_ctx * n_chunk]):
    sys.exit("token streams differ")
nv = 2 * ((n_vocab + 1) // 2) + 4
first = n_ctx // 2
n_tok = n_ctx - 1 - first
mb = np.memmap(a.base, dtype=np.uint16, mode="r", offset=off)
mo = np.memmap(a.other, dtype=np.uint16, mode="r", offset=off2)

def logp(rec):
    sc, mn = rec[:4].copy().view(np.float32)
    q = rec[4 : 4 + n_vocab].astype(np.float64)
    lp = mn + sc * q
    m = lp.max()
    lp -= m + np.log(np.exp(lp - m).sum())  # renormalise after the 16-bit quantisation
    return lp

rows = []
for c in range(n_chunk):
    for i in range(n_tok):
        r = c * n_tok + i
        lb = logp(mb[r * nv : (r + 1) * nv]); lo = logp(mo[r * nv : (r + 1) * nv])
        pb = np.exp(lb)
        kld = float(np.sum(pb * (lb - lo)))
        pos = first + i
        nxt = int(toks[c * n_ctx + pos + 1])
        rows.append((kld, c, pos, int(toks[c * n_ctx + pos]), nxt, -lb[nxt], -lo[nxt], int(lb.argmax()), int(lo.argmax())))
    print(f"chunk {c}: mean KLD {np.mean([x[0] for x in rows[-n_tok:]]):.6f}", flush=True)

arr = np.array(rows, dtype=np.float64)
print(f"all: mean KLD {arr[:,0].mean():.6f}  max {arr[:,0].max():.3f}  same top {np.mean(arr[:,7]==arr[:,8])*100:.2f}%")
if a.dump:
    np.savez(a.dump, rows=arr, toks=toks[: n_ctx * n_chunk])

piece = lambda t: str(t)
ctrl = set()
if a.gguf:
    # gguf-py from llama.cpp's tree (GGUF_PY) or the gguf package from PyPI.
    if os.environ.get("GGUF_PY"):
        sys.path.insert(0, os.environ["GGUF_PY"])
    from gguf import GGUFReader
    rd = GGUFReader(a.gguf)
    fl = rd.fields["tokenizer.ggml.tokens"]
    vocab = [bytes(fl.parts[i]).decode("utf-8", "replace") for i in fl.data]
    tt = rd.fields.get("tokenizer.ggml.token_type")
    if tt is not None:
        types = [int(tt.parts[i][0]) for i in tt.data]
        ctrl = {i for i, t in enumerate(types) if t == 3}
    piece = lambda t: repr(vocab[t])

order = np.argsort(-arr[:, 0])
print(f"\nTop {a.top} positions (KLD, chunk, pos, token at pos -> next token, NLL base / other, top base / other):")
for k in order[: a.top]:
    kld, c, pos, cur, nxt, nb, no, tb, to = arr[k]
    c, pos = int(c), int(pos)
    ctx = "".join(piece(int(t)) if int(t) in ctrl else (vocab[int(t)] if a.gguf else f" {int(t)}")
                  for t in toks[c * n_ctx + max(0, pos - 12) : c * n_ctx + pos + 1])
    print(f"{kld:8.3f} c{c} p{pos:4d} {piece(int(cur))}->{piece(int(nxt))} nll {nb:.2f}/{no:.2f} "
          f"top {piece(int(tb))}/{piece(int(to))} | {ctx[-120:]!r}")

if ctrl:
    is_c = np.array([int(x) in ctrl for x in arr[:, 3]])
    nx_c = np.array([int(x) in ctrl for x in arr[:, 4]])
    for name, m in (("at control token", is_c), ("next is control", nx_c), ("neither", ~is_c & ~nx_c)):
        if m.any():
            print(f"{name:18s}: n={m.sum():5d} mean KLD {arr[m,0].mean():.5f} sum share {arr[m,0].sum()/arr[:,0].sum()*100:5.1f}%"
                  f" >1 nat: {(arr[m,0]>1).sum()}")
