#!/usr/bin/env python3
"""unet_compare.py REF A [B ...]: unet_eval.py outputs against the float32 reference, and A against each B.

For the UNet output and for every block, per noise level: relative L2 (|x - ref| / |ref|), mean abs difference over
the reference's std, max abs difference and the element where it is. Then the ratio of each run's relative L2 to
A's, block by block, which shows the first block where two builds' distances from the reference part.
"""
import sys

import torch


def stats(x, r):
    d = (x.double() - r.double())
    a = d.abs()
    i = int(a.argmax())
    return {"rl2": (d.norm() / r.double().norm()).item(), "mad": (a.mean() / r.double().std()).item(),
            "max": a.max().item(), "at": tuple(int(v) for v in torch.unravel_index(torch.tensor(i), a.shape))}


def main():
    ref = torch.load(sys.argv[1])
    runs = {p: torch.load(p) for p in sys.argv[2:]}
    first = sys.argv[2]
    for lvl in ref:
        print(f"\n=== {lvl}: sigma {ref[lvl]['sigma']:.4f}")
        keys = ["unet"] + sorted(k for k in ref[lvl] if k not in ("unet", "sigma"))
        for p, r in runs.items():
            s = stats(r[lvl]["unet"], ref[lvl]["unet"])
            print(f"{p} vs reference, UNet output: rel L2 {s['rl2']:.3e}, mean abs / std {s['mad']:.3e}, "
                  f"max abs {s['max']:.3e} at {s['at']}")
        for p, r in runs.items():
            if p == first:
                continue
            s = stats(r[lvl]["unet"], runs[first][lvl]["unet"])
            print(f"{p} vs {first}, UNet output: rel L2 {s['rl2']:.3e}, mean abs / std {s['mad']:.3e}, "
                  f"max abs {s['max']:.3e} at {s['at']}")
        print("block    " + "  ".join(f"{p.split('/')[-1]:>22}" for p in runs) + "   (rel L2 vs reference; ratio to the first)")
        for k in keys:
            vals = [stats(r[lvl][k], ref[lvl][k])["rl2"] for r in runs.values()]
            print(f"{k:8} " + "  ".join(f"{v:12.3e} x{v / vals[0]:7.2f}" for v in vals))


if __name__ == "__main__":
    main()
