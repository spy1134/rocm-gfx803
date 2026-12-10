"""shim_accuracy.py [--cpu-inputs]: the 46 GEMMs of correctness-suite/pytorch/shim_equal.py (same seed, same order)
with the error of each GPU result against a float64 product of the same inputs on the CPU.

When two builds give results that are not bit-identical, this shows whether either is less accurate. Per case: an
md5 of the inputs (equal digests mean both builds multiplied the same numbers), an md5 of the result, the largest
absolute error divided by the largest absolute reference value, and the share of elements within 1e-6 of that scale.
shim_equal.py draws its inputs on the GPU, so a change in the device's random-number code changes them;
--cpu-inputs draws them on the CPU and copies them over, so that two builds multiply the same numbers and their
results can be compared bit for bit. --ref LOG compares each case's input and result digests with an earlier run's
output (LOG) and reports the cases that differ.
Exit 1 if any case is above 1e-5 relative or not finite, or (with --ref) if any result digest differs.
"""
import hashlib
import sys
import torch

torch.manual_seed(1234)
bad = 0
CPU_IN = "--cpu-inputs" in sys.argv
REF = {}
if "--ref" in sys.argv:
    for line in open(sys.argv[sys.argv.index("--ref") + 1]):
        if " in=" in line and " out=" in line:
            key = line[:36].strip()
            REF[key] = (line.split(" in=")[1].split()[0], line.split(" out=")[1].split()[0])
digest_diff = 0


def randn(*shape):
    return torch.randn(*shape).cuda() if CPU_IN else torch.randn(*shape, device="cuda")


def report(key, inputs, got, ref):
    global bad, digest_diff
    h = hashlib.md5()
    for t in inputs:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    g, r = got.detach().double().cpu(), ref
    scale = r.abs().max().item()
    e = (g - r).abs().max().item() / scale
    within = ((g - r).abs() <= 1e-6 * scale).double().mean().item()
    ok = e <= 1e-5
    bad += not ok
    o = hashlib.md5(got.detach().cpu().contiguous().numpy().tobytes()).hexdigest()[:10]
    same = ""
    if REF:
        ri, ro = REF.get(key, ("", ""))
        same = " same-as-ref" if (ri, ro) == (h.hexdigest()[:10], o) else f" DIFFERS-FROM-REF(in {'same' if ri == h.hexdigest()[:10] else 'differs'})"
        digest_diff += not same.startswith(" same")
    print(f"{key:36s} in={h.hexdigest()[:10]} out={o} relerr={e:.3e} within1e-6={within:.4f} {'ok' if ok else 'WRONG'}{same}", flush=True)


def mm(tag, M, K, N, ta, tb):
    a = randn(K, M).t() if ta else randn(M, K)
    b = randn(N, K).t() if tb else randn(K, N)
    report(f"{tag} mm {M}x{K}x{N} ta{int(ta)} tb{int(tb)}", (a, b), a @ b, a.double().cpu() @ b.double().cpu())


def bmm(tag, B, M, K, N, ta, tb):
    a = randn(B, K, M).transpose(1, 2) if ta else randn(B, M, K)
    b = randn(B, N, K).transpose(1, 2) if tb else randn(B, K, N)
    report(f"{tag} bmm {B}x{M}x{K}x{N} ta{int(ta)} tb{int(tb)}", (a, b), torch.bmm(a, b),
           torch.bmm(a.double().cpu(), b.double().cpu()))


for ta in (False, True):
    for tb in (False, True):
        for (M, K, N) in [(37, 29, 53), (1, 77, 1000), (64, 64, 64), (1000, 3, 17), (320, 2880, 4096), (512, 4608, 1024), (4100, 40, 33)]:
            mm("s", M, K, N, ta, tb)
        for (B, M, K, N) in [(8, 4096, 40, 256), (8, 77, 40, 300), (3, 17, 33, 19), (8, 256, 4096, 40)]:
            bmm("b", B, M, K, N, ta, tb)
c = randn(300, 200); a = randn(300, 150); b = randn(150, 200)
report("addmm beta=0.5 alpha=2", (c, a, b), torch.addmm(c, a, b, beta=0.5, alpha=2.0),
       torch.addmm(c.double().cpu(), a.double().cpu(), b.double().cpu(), beta=0.5, alpha=2.0))
c = randn(4, 90, 70); a = randn(4, 90, 60); b = randn(4, 60, 70)
report("baddbmm beta=0.7 alpha=0.3", (c, a, b), torch.baddbmm(c, a, b, beta=0.7, alpha=0.3),
       torch.baddbmm(c.double().cpu(), a.double().cpu(), b.double().cpu(), beta=0.7, alpha=0.3))
print(f"RESULT shim_accuracy: {bad} of 46 above 1e-5" + (f"; {46 - digest_diff} of 46 bit-identical to the reference" if REF else ""))
sys.exit(1 if bad or digest_diff else 0)
