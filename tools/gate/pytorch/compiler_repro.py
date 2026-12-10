"""compiler_repro.py: the PyTorch-level reproducers of the four gfx8 compiler fixes (patches/llvm), on the card
against the CPU.

  mixed  eight binary elementwise ops on an fp16 and an fp32 tensor at 1000, 1,052,672 and 1,048,577 elements.
         A count that is not a multiple of 16384 runs the last block through a non-inlined helper that builds a
         generic pointer to its stack (fixes 0001 and 0002); without them the process ends with a memory fault.
  mode   torch.mode of fp16 slices (fix 0003: the dynamic shared buffer must not overlap the 2-byte static `mode`)
         and of fp16 slices sorted by rocPRIM's merge sort (fix 0004).
  sort   torch.sort and argsort of fp16 at sizes that reach the merge and radix sorts (fix 0004 for the merge sort).

Usage: compiler_repro.py [mixed|mode|sort]... (default all three). Exit 1 if any case is wrong.
"""
import sys
import torch

torch.cuda.set_per_process_memory_fraction(0.3)
bad = 0


def report(label, ok, detail=""):
    global bad
    bad += not ok
    print(f"{'ok   ' if ok else 'WRONG'} {label} {detail}", flush=True)


def mixed():
    ops = {
        "maximum": lambda x, y: torch.maximum(x, y),
        "atan2": lambda x, y: torch.atan2(x, y),
        "fmod": lambda x, y: torch.fmod(x, y),
        "hypot": lambda x, y: torch.hypot(x, y),
        "logaddexp": lambda x, y: torch.logaddexp(x, y),
        "sigmoid_backward": lambda x, y: torch.ops.aten.sigmoid_backward(x, torch.sigmoid(y)),
        "gelu_backward": lambda x, y: torch.ops.aten.gelu_backward(x, y),
        "mse": lambda x, y: torch.nn.functional.mse_loss(x, y, reduction="none"),
    }
    for n in (1000, 1052672, 1048577):
        torch.manual_seed(0)
        a = (torch.randn(n) * 3).half()
        b = torch.randn(n) * 3
        for name, f in ops.items():
            out = f(a.cuda(), b.cuda())
            torch.cuda.synchronize()
            o, r = out.cpu().float(), f(a, b).float()
            wrong = int((~torch.isclose(o, r, rtol=1e-3, atol=1e-3, equal_nan=True)).sum())
            report(f"mixed {name} n={n} {out.dtype}", wrong == 0, f"wrong={wrong}")


def mode():
    x = torch.tensor([1, 2, 2, 3, 3, 3, 0.5]).half()
    v, i = x.cuda().mode()
    report("mode fp16 [1,2,2,3,3,3,0.5]", v.item() == 3.0 and x[i.item()].item() == 3.0, f"value {v.item()}")
    for dt in (torch.float16, torch.float32):
        for n in (7, 64, 65, 200, 1000, 4096, 20000):
            torch.manual_seed(n)
            x = torch.randint(-30, 30, (5, n)).to(dt)
            vg, ig = x.cuda().mode(-1)
            vg, ig = vg.cpu(), ig.cpu()
            cg = (x == vg[:, None]).sum(-1)
            cc = (x == x.mode(-1)[0][:, None]).sum(-1)
            ok = torch.equal(cg, cc) and torch.equal(x.gather(-1, ig[:, None])[:, 0], vg)
            report(f"mode {dt} 5x{n}", ok)


def sort():
    for n in (100, 1000, 4097, 100_000, 300_000, 1_000_000):
        torch.manual_seed(n)
        x = torch.randn(n).half()
        for desc in (False, True):
            vg, ig = x.cuda().sort(descending=desc, stable=True)
            vc, ic = x.sort(descending=desc, stable=True)
            report(f"sort fp16 n={n} desc={desc}", torch.equal(vg.cpu(), vc) and torch.equal(ig.cpu(), ic))
    for shape in ((64, 5000), (5000, 64), (3, 300_000)):
        torch.manual_seed(1)
        x = torch.randn(shape).half()
        vg, ig = x.cuda().sort(dim=-1, stable=True)
        vc, ic = x.sort(dim=-1, stable=True)
        report(f"sort fp16 {shape}", torch.equal(vg.cpu(), vc) and torch.equal(ig.cpu(), ic))
        report(f"argsort fp16 {shape}", torch.equal(x.cuda().argsort(dim=-1, stable=True).cpu(), x.argsort(dim=-1, stable=True)))


groups = {"mixed": mixed, "mode": mode, "sort": sort}
for g in sys.argv[1:] or list(groups):
    groups[g]()
print(f"RESULT compiler_repro: {bad} wrong")
sys.exit(1 if bad else 0)
