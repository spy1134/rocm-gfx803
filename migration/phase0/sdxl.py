#!/usr/bin/env python3
"""sdxl.py PREFIX RUNS: queue one fixed SDXL txt2img workflow RUNS times on a ComfyUI at 127.0.0.1:8189.

Pony Diffusion V6 XL (an SDXL checkpoint), 1024 x 1024, 20 euler steps, normal schedule, CFG 7, seed 42, batch 1.
Each run saves the image (PREFIX_runN) and the final latent before the VAE (latents/PREFIX_runN) in ComfyUI's output
folder, and prints its wall time. Every run uses the same seed: the difference between two runs is the tolerance a
later build is held to.
"""
import json, sys, time, urllib.request

prefix, runs = sys.argv[1], int(sys.argv[2])
CKPT = "Pony/ponyDiffusionV6XL_v6StartWithThisOne.safetensors"


def post(p, d=None):
    r = urllib.request.Request("http://127.0.0.1:8189" + p, json.dumps(d).encode() if d else None,
                               {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r))


def wf(tag):
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "a lighthouse on a cliff at sunset, detailed oil painting", "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "blurry, low quality", "clip": ["1", 1]}},
        "4": {"class_type": "EmptyLatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
        "5": {"class_type": "KSampler", "inputs": {"model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0],
              "latent_image": ["4", 0], "seed": 42, "steps": 20, "cfg": 7.0, "sampler_name": "euler",
              "scheduler": "normal", "denoise": 1.0}},
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": f"{prefix}_{tag}"}},
        "8": {"class_type": "SaveLatent", "inputs": {"samples": ["5", 0], "filename_prefix": f"latents/{prefix}_{tag}"}},
    }


for i in range(runs):
    tag = f"run{i}"
    t = time.time(); pid = post("/prompt", {"prompt": wf(tag)})["prompt_id"]
    while True:
        h = json.load(urllib.request.urlopen(f"http://127.0.0.1:8189/history/{pid}"))
        if pid in h:
            break
        time.sleep(0.5)
    st = h[pid]["status"]["status_str"]
    print(f"{prefix} {tag}: {st} {time.time() - t:.1f} s wall", flush=True)
    if st != "success":
        print(json.dumps(h[pid]["status"])[:2000]); sys.exit(1)
