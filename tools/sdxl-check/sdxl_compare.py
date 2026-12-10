#!/usr/bin/env python3
"""sdxl_compare.py NEW_OUT BASE_OUT: the latents and images of a fixed SDXL run (migration/phase0/sdxl.py) against
the baseline's.

NEW_OUT and BASE_OUT are ComfyUI output folders holding sdxl_runN_*.png and latents/sdxl_runN_*.latent. Prints, per
run of NEW_OUT: the md5 of the latent (float32 bytes) and of the decoded pixels, and whether they equal the baseline's
run1; for runs that differ, the size and place of the difference: max and mean abs difference of the latent, max
abs relative to the baseline's largest value, the element and channel of the largest difference, the share of
elements off by more than 1e-3 and 1e-1, and for the image the max pixel difference and the share of pixels that
differ. Then the same between the runs of NEW_OUT (its own repeat tolerance). Exit 0 when every run's latent is
bit-identical to the baseline, 1 when one differs, 2 when files are missing.
"""
import glob
import hashlib
import sys

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file


def load(out, run):
    lat = glob.glob(f"{out}/latents/sdxl_{run}_*.latent")
    img = glob.glob(f"{out}/sdxl_{run}_*.png")
    if len(lat) != 1 or len(img) != 1:
        return None
    x = load_file(lat[0])["latent_tensor"].contiguous()
    i = np.asarray(Image.open(img[0]))
    return x, i


def md5(a):
    return hashlib.md5(a.tobytes()).hexdigest()


def diff(name, a, b):
    xa, ia = a
    xb, ib = b
    d = (xa.double() - xb.double()).abs()
    if d.max() == 0 and np.array_equal(ia, ib):
        print(f"  {name}: bit-identical (latent and pixels)")
        return True
    flat = int(d.argmax())
    idx = np.unravel_index(flat, tuple(d.shape))
    per_ch = [f"{d[:, c].max().item():.3e}" for c in range(d.shape[1])]
    ii = np.abs(ia.astype(np.int32) - ib.astype(np.int32))
    print(f"  {name}: latent max abs {d.max().item():.3e} at {tuple(int(v) for v in idx)} "
          f"(values {xa.flatten()[flat].item():.6f} vs {xb.flatten()[flat].item():.6f}), "
          f"mean abs {d.mean().item():.3e}, max rel to the largest value {(d.max() / xb.double().abs().max()).item():.3e}, "
          f"per-channel max {per_ch}, elements off > 1e-3 {(d > 1e-3).double().mean().item() * 100:.3f}%, "
          f"> 1e-1 {(d > 1e-1).double().mean().item() * 100:.3f}%; "
          f"image max pixel diff {ii.max()}, pixels differing {(ii > 0).any(-1).mean() * 100:.3f}%")
    return False


def main():
    new, base = sys.argv[1], sys.argv[2]
    ref = load(base, "run1")
    if ref is None:
        print(f"baseline run1 missing in {base}")
        return 2
    runs = {r: load(new, r) for r in ("run0", "run1", "run2")}
    if any(v is None for v in runs.values()):
        print(f"missing runs in {new}: {[r for r, v in runs.items() if v is None]}")
        return 2
    print(f"baseline run1: latent md5 {md5(ref[0].numpy())}, pixels md5 {md5(ref[1])}, "
          f"mean {ref[0].double().mean().item():.6f} std {ref[0].double().std().item():.6f}")
    same = True
    for r, v in runs.items():
        x = v[0].double()
        print(f"{r}: shape {tuple(v[0].shape)} {v[0].dtype} finite {bool(torch.isfinite(x).all())} "
              f"mean {x.mean().item():.6f} std {x.std().item():.6f} latent md5 {md5(v[0].numpy())} pixels md5 {md5(v[1])}")
        same &= diff(f"{r} vs baseline run1", v, ref)
    print("repeat tolerance of the new build:")
    diff("run1 vs run2", runs["run1"], runs["run2"])
    diff("run0 vs run1", runs["run0"], runs["run1"])
    print("SDXL LATENT " + ("BIT-IDENTICAL TO THE BASELINE" if same else "DIFFERS FROM THE BASELINE"))
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
