"""int_mm.py: torch._int_mm (int8 x int8 -> int32) on the card against the exact integer product on the CPU.

18 cases: six shapes (17x8x8 to 2048x6144x2048, odd row counts included) with plain, transposed-A and transposed-B
inputs, then the time of 2048^3. Every case must be bit-exact; an error raised by the library counts as wrong.
Exit 1 if any case is wrong.
"""
import sys
import time
import torch

torch.cuda.set_per_process_memory_fraction(0.6)
torch.manual_seed(0)
bad = 0
shapes = [(17, 8, 8), (33, 64, 24), (129, 256, 72), (1000, 1024, 1000), (1024, 4096, 64), (2048, 6144, 2048)]
for (M, K, N) in shapes:
    for layout in ("plain", "transA", "transB"):
        a = torch.randint(-128, 128, (M, K), dtype=torch.int8)
        b = torch.randint(-128, 128, (K, N), dtype=torch.int8)
        ag = a.cuda() if layout != "transA" else a.t().contiguous().cuda().t()
        bg = b.cuda() if layout != "transB" else b.t().contiguous().cuda().t()
        try:
            g = torch._int_mm(ag, bg).cpu()
            # Exact in float64: every partial sum is an integer below 128 * 128 * 6144 < 2^53.
            ok = torch.equal(g.long(), (a.double() @ b.double()).long())
            msg = ""
        except Exception as e:
            ok, msg = False, str(e).splitlines()[0][:160]
        bad += not ok
        print(f"{'ok   ' if ok else 'WRONG'} {M}x{K}x{N} {layout} {msg}", flush=True)
a = torch.randint(-128, 128, (2048, 2048), dtype=torch.int8, device="cuda")
b = torch.randint(-128, 128, (2048, 2048), dtype=torch.int8, device="cuda")
try:
    for _ in range(3):
        torch._int_mm(a, b)
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(10):
        torch._int_mm(a, b)
    torch.cuda.synchronize(); t = (time.time() - t0) / 10
    print(f"2048^3: {t * 1e3:.2f} ms, {2 * 2048 ** 3 / t / 1e12:.2f} TOPS")
except Exception as e:
    print("2048^3 timing: error", str(e).splitlines()[0][:160])
print(f"RESULT int_mm: {18 - bad} of 18 exact")
sys.exit(1 if bad else 0)
