#!/usr/bin/env python3
"""unet_eval.py ref|card OUT [--node DIR]: one SDXL UNet evaluation per noise level on fixed inputs, with the output of
every UNet block saved, so that two builds can be held against a float32 reference on the CPU.

Run in a ComfyUI image with the checkpoint of the SDXL check in sdxl.py (Pony Diffusion V6 XL) under /opt/ComfyUI/models and an
IO folder at /io.

  ref   float32 on the CPU. Draws the inputs first, once, and saves them to /io/inputs.pt: the conditioning of the
        positive prompt of sdxl.py (CLIP on the CPU, float32; 1024 x 1024 size conditioning), and Gaussian noise from a
        CPU generator with a fixed seed. Two points of the schedule: sigma_max, where the sampler starts (pure noise),
        and sigma 0.5 on the baseline's final latent (/io/base.latent) plus noise, near the end of sampling.
        A later ref run reuses inputs.pt.
  card  the model as ComfyUI loads it for sdxl.py (float16 weights, ComfyUI's apply_model casting), on the GPU,
        on the inputs from /io/inputs.pt. --node DIR loads the ComfyUI-gfx803-attention node from DIR first, as
        ComfyUI imports a custom node; without it the attention is ComfyUI's split attention
        (--use-split-cross-attention, the image's setting) and group norm is PyTorch's.

Writes OUT (a torch file): per noise level, the UNet's own output (the noise prediction, before ComfyUI turns it
into the denoised latent) and the output of every input block, the middle block and every output block, all as
float32 on the CPU.
"""
import argparse
import importlib.util
import os
import sys

sys.path.insert(0, "/opt/ComfyUI")
ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=("ref", "card"))
ap.add_argument("out")
ap.add_argument("--node")
a = ap.parse_args()

import comfy.options
comfy.options.enable_args_parsing()
sys.argv = ["main.py", "--use-split-cross-attention", "--disable-dynamic-vram"] + (["--cpu"] if a.mode == "ref" else [])
import torch
import comfy.model_management
import comfy.ldm.modules.attention
import comfy.sd
from safetensors.torch import load_file

CKPT = "/opt/ComfyUI/models/checkpoints/Pony/ponyDiffusionV6XL_v6StartWithThisOne.safetensors"
PROMPT = "a lighthouse on a cliff at sunset, detailed oil painting"
SIGMA_LOW = 0.5

if a.node:
    sys.path.insert(0, a.node)
    spec = importlib.util.spec_from_file_location("gfx803node", os.path.join(a.node, "__init__.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    if comfy.ldm.modules.attention.optimized_attention.__name__ == "attention_split":
        sys.exit("the node did not replace ComfyUI's attention")
print("attention:", comfy.ldm.modules.attention.optimized_attention.__name__, flush=True)

dtype = torch.float32 if a.mode == "ref" else torch.float16
dev = torch.device("cpu") if a.mode == "ref" else torch.device("cuda")
out = comfy.sd.load_checkpoint_guess_config(CKPT, output_vae=False, output_clip=a.mode == "ref",
                                            model_options={"dtype": dtype})
patcher, clip = out[0], out[1]
bm = patcher.model
ms = bm.model_sampling

inputs = "/io/inputs.pt"
if a.mode == "ref" and not os.path.exists(inputs):
    tokens = clip.tokenize(PROMPT)
    cond, pooled = clip.encode_from_tokens(tokens, return_pooled=True)
    y = bm.encode_adm(pooled_output=pooled, width=1024, height=1024)
    g = torch.Generator().manual_seed(803)
    noise = torch.randn((1, 4, 128, 128), generator=g, dtype=torch.float32)
    base = bm.process_latent_in(load_file("/io/base.latent")["latent_tensor"].float())
    smax = float(ms.sigma_max)
    torch.save({"cond": cond.float().cpu(), "y": y.float().cpu(), "points": {
        "high": (smax, noise * smax), "low": (SIGMA_LOW, base + noise * SIGMA_LOW)}}, inputs)
inp = torch.load(inputs)
print("inputs:", {k: (s, tuple(x.shape)) for k, (s, x) in inp["points"].items()}, tuple(inp["cond"].shape),
      tuple(inp["y"].shape), flush=True)

bm.to(dev)
dm = bm.diffusion_model
# The UNet runs each block's layers one by one (forward_timestep_embed), never the block module itself, so a block's
# output is its last layer's.
names = {}
for i, b in enumerate(dm.input_blocks):
    names[b[-1]] = f"in{i:02d}"
names[dm.middle_block[-1]] = "mid"
for i, b in enumerate(dm.output_blocks):
    names[b[-1]] = f"out{i:02d}"
names[dm] = "unet"
cur = {}
hooks = [mod.register_forward_hook(lambda mod, i, o: cur.__setitem__(names[mod], o.detach().float().cpu()))
         for mod in names]

res = {}
with torch.no_grad():
    for k, (sigma, x) in inp["points"].items():
        cur.clear()
        s = torch.tensor([sigma], device=dev)
        bm.apply_model(x.to(dev), s, c_crossattn=inp["cond"].to(dev), y=inp["y"].to(dev))
        if dev.type == "cuda":
            torch.cuda.synchronize()
        res[k] = {"sigma": sigma, **dict(cur)}
        e = cur["unet"]
        print(f"{k}: sigma {sigma:.4f} unet output std {e.std():.5f} finite {bool(torch.isfinite(e).all())} "
              f"blocks {len(cur) - 1}", flush=True)
for h in hooks:
    h.remove()
torch.save(res, a.out)
print("saved", a.out, flush=True)
