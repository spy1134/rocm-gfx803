#!/usr/bin/env python3
"""Convert a directional-ablation edit into a projection adapter for llama.cpp (patch 191,
patches/ollama/llama-cpp-sched/).

    PYTHONPATH=<llama.cpp>/gguf-py tools/projection_adapter.py EDIT.safetensors OUT.gguf

The edit is a set of weight changes W' = W - s B B^T W, where B is an orthonormal [n_embd, rank] basis and the
product acts on the output rows of each weight. It is stored as one safetensors file with, per edited weight,
"<hf weight name>.B" (F32 [n_embd, rank]) and "<hf weight name>.s" (F32 [1]); OpenUncensored's
Qwen4-35B-A3B edit is in this form (78 weights in layers 8-33, rank 2, s = 1.5).

Because the change is linear in each weight's output, applying it to the output of a sublayer is the same edit:
y' = y - s B (B^T y). The adapter therefore holds one basis per layer and output site instead of a changed copy
of every weight:

    blk.N.proj_attn_out   the token mixer's output (attention o_proj or linear-attention out_proj)
    blk.N.proj_ffn_out    the FFN's output (shared expert plus routed experts, or a dense MLP)

One projection of a site's output equals the edit only when every weight that writes into the site carries the
same B and s; the converter checks that, and refuses edits that touch only part of a site (for example the
routed experts of a layer but not its shared expert). The routed experts' sum commutes with the projection
because each expert's down product is edited with the layer's single B, and the router weights are scalars.

llama-server loads the result like a LoRA (--lora FILE, --lora-scaled FILE:S, --lora-init-without-apply) and
takes the same per-request field, "lora": [{"id": 0, "scale": S}]. Scale 1 is the edit as published (s from the
file), 0 removes the adapter from the graph, and any other value multiplies s. Unlike a LoRA, an
active projection adapter keeps the MoE cache's CPU share (the fixed hot-expert list) in use.
"""
import argparse, json, re, struct, sys

import numpy as np

try:
    import gguf
except ImportError:
    sys.exit("gguf-py not found: set PYTHONPATH to the gguf-py folder of a llama.cpp checkout")

# Hugging Face weight name (after "model.language_model.layers.N.") -> output site
SITES = {
    "self_attn.o_proj.weight": "attn_out",
    "linear_attn.out_proj.weight": "attn_out",
    "mlp.shared_expert.down_proj.weight": "ffn_out",
    "mlp.experts.down_proj": "ffn_out",
    "mlp.down_proj.weight": "ffn_out",
}
# weights that write into the same site and must therefore be edited together
TOGETHER = [{"mlp.shared_expert.down_proj.weight", "mlp.experts.down_proj"}]


def read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for key, info in header.items():
            if key == "__metadata__":
                continue
            if info["dtype"] != "F32":
                sys.exit(f"{key}: dtype {info['dtype']}, expected F32")
            a, b = info["data_offsets"]
            f.seek(base + a)
            out[key] = np.frombuffer(f.read(b - a), dtype="<f4").reshape(info["shape"]).copy()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("edit")
    ap.add_argument("out")
    ap.add_argument("--arch", default="qwen4exp", help="general.architecture of the base model (default qwen4exp)")
    ap.add_argument("--name", default=None, help="general.name of the adapter")
    args = ap.parse_args()

    raw = read_safetensors(args.edit)
    layers = {}  # il -> {hf name: (B, s)}
    for key in raw:
        if not key.endswith(".B"):
            continue
        hf = key[:-2]
        m = re.match(r"(?:model\.)?(?:language_model\.)?layers\.(\d+)\.(.+)$", hf)
        if not m or m.group(2) not in SITES:
            sys.exit(f"{hf}: not a weight this converter knows how to place")
        if hf + ".s" not in raw:
            sys.exit(f"{hf}: basis without a strength (.s)")
        layers.setdefault(int(m.group(1)), {})[m.group(2)] = (raw[key], float(raw[hf + ".s"].reshape(-1)[0]))

    strengths = set()
    tensors = []
    for il in sorted(layers):
        edits = layers[il]
        for group in TOGETHER:
            if group & edits.keys() and not group <= edits.keys():
                sys.exit(f"layer {il}: {sorted(group & edits.keys())} edited without {sorted(group - edits.keys())}, "
                         "which write into the same output: a projection of that output would also edit them")
        by_site = {}
        for hf, (B, s) in edits.items():
            by_site.setdefault(SITES[hf], []).append((hf, B, s))
        for site, items in sorted(by_site.items()):
            hf0, B0, s0 = items[0]
            for hf, B, s in items[1:]:
                if B.shape != B0.shape or not np.array_equal(B, B0) or s != s0:
                    sys.exit(f"layer {il}: {hf} and {hf0} write into {site} with different bases or strengths, "
                             "so one projection of the output is not the edit")
            if B0.ndim != 2 or B0.shape[1] > B0.shape[0]:
                sys.exit(f"layer {il} {hf0}: basis shape {B0.shape}, expected [n_embd, rank]")
            gram = B0.T @ B0
            off = float(np.abs(gram - np.eye(gram.shape[0])).max())
            strengths.add(s0)
            tensors.append((f"blk.{il}.proj_{site}", np.ascontiguousarray(B0.T, dtype=np.float32)))
            print(f"blk.{il}.proj_{site:8s} rank {B0.shape[1]} s {s0:g} from {len(items)} weight(s), "
                  f"|B^T B - I| {off:.1e}")

    if not tensors:
        sys.exit("no edited weights found")
    if len(strengths) != 1:
        sys.exit(f"strengths differ between sites ({sorted(strengths)}): the adapter stores one strength")
    strength = strengths.pop()

    w = gguf.GGUFWriter(args.out, args.arch)
    w.add_type("adapter")
    w.add_string("adapter.type", "projection")
    w.add_float32("adapter.projection.strength", strength)
    w.add_name(args.name or "projection adapter from " + args.edit.rsplit("/", 1)[-1])
    for name, data in tensors:
        w.add_tensor(name, data)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {args.out}: {len(tensors)} bases, strength {strength:g}")


if __name__ == "__main__":
    main()
