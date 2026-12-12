# conv_check16.py TAG DTYPE: 3x3 stride-1 pad-1 convs (forward and input gradient, frozen
# weights as in LoRA training) in fp16 or fp32 against a float64 CPU reference computed
# from the same rounded inputs, with timings. Run under different MIOPEN_DEBUG_* settings
# to compare solvers. The exit status is 1 when any shape is BAD, so a gate script that runs
# it stops on a wrong answer.
import sys, time, torch, torch.nn.functional as F
torch.cuda.set_per_process_memory_fraction(0.8)
torch.manual_seed(0)
tag, dt = sys.argv[1], {"fp16": torch.float16, "fp32": torch.float32}[sys.argv[2]]
tol = 2e-3 if dt == torch.float16 else 1e-4
shapes = [(320,320,64,64),(640,320,64,64),(320,640,32,32),(640,640,32,32),(1280,640,32,32),
          (640,1280,16,16),(1280,1280,16,16),(2560,1280,16,16),(1280,1280,8,8),(2560,1280,8,8),
          (320,320,48,64),(4,320,64,64),(320,4,64,64),(320,320,31,17)]
def bench(fn):
    for _ in range(3): fn()
    torch.cuda.synchronize(); t0 = time.time(); n = 0
    while time.time() - t0 < 0.3: fn(); n += 1
    torch.cuda.synchronize(); return (time.time() - t0) / n * 1e3
bad = 0; tot_f = tot_b = 0.0
for N in (1, 2):
    for (C, K, H, W) in (shapes if N == 1 else shapes[:3]):
        x = torch.randn(N, C, H, W).to(dt)
        w = (torch.randn(K, C, 3, 3) * (1 / (9 * C) ** 0.5)).to(dt)
        g = torch.randn(N, K, H, W).to(dt)
        xg = x.cuda().requires_grad_(True); wg = w.cuda(); gg = g.cuda()
        y = F.conv2d(xg, wg, padding=1); y.backward(gg); dx = xg.grad
        xc = x.double().requires_grad_(True)
        yc = F.conv2d(xc, w.double(), padding=1); yc.backward(g.double())
        ey = ((y.detach().double().cpu() - yc).abs().max() / yc.abs().max()).item()
        ed = ((dx.double().cpu() - xc.grad).abs().max() / xc.grad.abs().max()).item()
        ok = ey < tol and ed < tol and bool(torch.isfinite(y).all()) and bool(torch.isfinite(dx).all())
        bad += not ok
        xs = xg.detach()
        tf = bench(lambda: F.conv2d(xs, wg, padding=1))
        tb = bench(lambda: torch.nn.grad.conv2d_input(xs.shape, wg, gg, padding=1))
        tot_f += tf; tot_b += tb
        print(f"{tag} N={N} {C}->{K} {H}x{W}: fwd err {ey:.1e} {tf:.2f} ms | bwd err {ed:.1e} {tb:.2f} ms {'OK' if ok else 'BAD'}", flush=True)
print(f"{tag}: {bad} bad, total fwd {tot_f:.1f} ms bwd {tot_b:.1f} ms", flush=True)
sys.exit(1 if bad else 0)
