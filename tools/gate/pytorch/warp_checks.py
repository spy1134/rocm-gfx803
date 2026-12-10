"""warp_checks.py GROUP...: PyTorch operators whose CUDA kernels count lanes per warp, on the card against the CPU.

On gfx8 the hardware runs 64-lane wavefronts and the host side of PyTorch sizes launches with that width; device code
that counts warps with a different width reduces, numbers or indexes only half of each wavefront. These groups cover
the kernels where that shows (layer norm, group norm, the block and warp reductions, index_put with accumulate,
embedding backward, the native batch norm, the radix select behind kthvalue/median/mode, the top-k gather). The
reference is float64 (or exact integer) on the CPU, from the same rounded inputs.

Groups that can end in a device assert when the counts are wrong (topk, kthvalue, median, mode) should run one per
process. Each group prints one line per failing case (up to 10) and a summary "GROUP name: N of M ok"; exit 1 if any
case of any group failed. NaN counts as wrong.
"""
import sys
import torch
import torch.nn.functional as F

torch.cuda.set_per_process_memory_fraction(0.6)
dev = "cuda"
total_bad = 0


class Group:
    def __init__(self, name):
        self.name, self.n, self.bad = name, 0, 0

    def check(self, label, ok, detail=""):
        self.n += 1
        if not ok:
            self.bad += 1
            if self.bad <= 10:
                print(f"WRONG {self.name} {label} {detail}", flush=True)

    def close(self, label, got, ref, tol):
        """|got - ref| <= tol * (1 + |ref|) everywhere; NaN fails."""
        g, r = got.detach().double().cpu(), ref.detach().double().cpu()
        d = (g - r).abs()
        ok = bool((d <= tol * (1 + r.abs())).all()) and g.shape == r.shape
        self.check(label, ok, f"max abs err {d.max().item() if d.numel() else 0:.2e}")

    def done(self):
        global total_bad
        total_bad += self.bad
        print(f"GROUP {self.name}: {self.n - self.bad} of {self.n} ok", flush=True)


def g_reduce():
    G = Group("reduce")
    for n in (1, 31, 32, 33, 63, 64, 65, 127, 128, 255, 256, 1000, 1024, 4096, 65537, 1 << 20):
        G.check(f"sum ones n={n}", torch.ones(n, device=dev).sum().item() == n)
        for dt in (torch.float32, torch.float16):
            x = torch.randn(7, n).to(dt)
            xg = x.to(dev)
            tol = 1e-5 if dt == torch.float32 else 2e-3
            G.close(f"sum {dt} n={n}", xg.sum(-1), x.double().sum(-1), tol * n ** 0.5)
            G.close(f"max {dt} n={n}", xg.amax(-1), x.double().amax(-1), 0)
            G.check(f"argmax {dt} n={n}", torch.equal(x.gather(-1, xg.argmax(-1, keepdim=True).cpu()),
                                                      x.amax(-1, keepdim=True)))
            if n > 1:
                G.close(f"var {dt} n={n}", xg.float().var(-1), x.double().var(-1), 1e-4)
            G.close(f"logsumexp {dt} n={n}", xg.float().logsumexp(-1), x.double().logsumexp(-1), 1e-5)
            G.close(f"norm {dt} n={n}", xg.float().norm(dim=-1), x.double().norm(dim=-1), 1e-5)
    G.done()


def g_layernorm():
    G = Group("layernorm")
    torch.manual_seed(0)
    for r in range(80):
        M, N = torch.randint(1, 300, (1,)).item(), torch.randint(1, 3000, (1,)).item()
        x, w, b = torch.randn(M, N), torch.randn(N), torch.randn(N)
        go = torch.randn(M, N)
        xg = x.to(dev).requires_grad_()
        y = F.layer_norm(xg, (N,), w.to(dev), b.to(dev)); y.backward(go.to(dev))
        xc = x.double().requires_grad_()
        yc = F.layer_norm(xc, (N,), w.double(), b.double()); yc.backward(go.double())
        G.close(f"run {r} fwd M={M} N={N}", y, yc, 1e-4)
        G.close(f"run {r} dx M={M} N={N}", xg.grad, xc.grad, 1e-4)
    for (M, N) in ((1, 64), (7, 1024), (100, 4096), (127, 129), (129, 768), (40000, 32), (33000, 64), (2, 320),
                   (4096, 320), (77, 768), (64, 1280)):
        for dt in (torch.float32, torch.float16):
            x, w, b, go = torch.randn(M, N).to(dt), torch.randn(N).to(dt), torch.randn(N).to(dt), torch.randn(M, N).to(dt)
            xg, wg, bg = (t.to(dev).requires_grad_() for t in (x, w, b))
            y = F.layer_norm(xg, (N,), wg, bg); y.backward(go.to(dev))
            xc, wc, bc = (t.double().requires_grad_() for t in (x, w, b))
            yc = F.layer_norm(xc, (N,), wc, bc); yc.backward(go.double())
            tol = 1e-4 if dt == torch.float32 else 1e-2
            G.close(f"fwd {dt} M={M} N={N}", y, yc, tol)
            G.close(f"dx {dt} M={M} N={N}", xg.grad, xc.grad, tol)
            G.close(f"dw {dt} M={M} N={N}", wg.grad, wc.grad, tol * M ** 0.5)
            G.close(f"db {dt} M={M} N={N}", bg.grad, bc.grad, tol * M ** 0.5)
    G.done()


def g_groupnorm():
    """The 1x1 shapes with more than 128 rows reach GammaBeta1dBackwardCUDAKernel2 (fixed 32x16 block)."""
    G = Group("groupnorm")
    for (N, C, H, W, g) in ((1, 32, 8, 8, 32), (2, 64, 16, 16, 32), (2, 320, 32, 32, 32), (1, 640, 16, 16, 32),
                            (3, 6, 5, 7, 3), (1, 128, 1, 1, 4), (2, 4, 64, 64, 2), (1, 1280, 8, 8, 32),
                            (256, 64, 1, 1, 8), (300, 32, 1, 1, 4), (129, 320, 1, 1, 32)):
        for dt in (torch.float32, torch.float16):
            x, w, b = torch.randn(N, C, H, W).to(dt), torch.randn(C).to(dt), torch.randn(C).to(dt)
            go = torch.randn(N, C, H, W).to(dt)
            xg, wg, bg = (t.to(dev).requires_grad_() for t in (x, w, b))
            y = F.group_norm(xg, g, wg, bg); y.backward(go.to(dev))
            xc, wc, bc = (t.double().requires_grad_() for t in (x, w, b))
            yc = F.group_norm(xc, g, wc, bc); yc.backward(go.double())
            tol = 1e-4 if dt == torch.float32 else 1e-2
            s = f"{dt} {N}x{C}x{H}x{W} g={g}"
            G.close(f"fwd {s}", y, yc, tol)
            G.close(f"dx {s}", xg.grad, xc.grad, tol)
            G.close(f"dw {s}", wg.grad, wc.grad, tol * (N * H * W) ** 0.5)
            G.close(f"db {s}", bg.grad, bc.grad, tol * (N * H * W) ** 0.5)
    G.done()


def g_indexput():
    G = Group("indexput")
    for n in (1000, 100_000, 1_000_000, 3_000_000):
        idx = torch.randint(0, 997, (n,))
        for width in (None, 1, 16, 63, 64, 65, 100):
            v = torch.randn(n) if width is None else torch.randn(n, width)
            shape = (1000,) if width is None else (1000, width)
            g = torch.zeros(shape, device=dev).index_put_((idx.to(dev),), v.to(dev), accumulate=True)
            c = torch.zeros(shape, dtype=torch.float64).index_put_((idx,), v.double(), accumulate=True)
            G.close(f"n={n} width={width}", g, c, 1e-6 * n ** 0.5)
            if n > 100_000 and width not in (None, 1):
                break
    G.done()


def g_embedding():
    G = Group("embedding")
    for nidx in (1, 31, 32, 64, 512, 3071, 3072, 3073, 4096):
        for dim in (1, 32, 64, 65):
            idx = torch.randint(0, 128, (nidx,))
            w = torch.randn(128, dim)
            go = torch.randn(nidx, dim)
            wg = w.to(dev).requires_grad_()
            F.embedding(idx.to(dev), wg).backward(go.to(dev))
            wc = w.double().requires_grad_()
            F.embedding(idx, wc).backward(go.double())
            G.close(f"backward nidx={nidx} dim={dim}", wg.grad, wc.grad, 1e-5)
    for mode in ("sum", "mean", "max"):
        idx = torch.randint(0, 500, (4000,)); off = torch.arange(0, 4000, 37)
        w = torch.randn(500, 96)
        wg = w.to(dev).requires_grad_()
        yg = F.embedding_bag(idx.to(dev), wg, off.to(dev), mode=mode); yg.sum().backward()
        wc = w.double().requires_grad_()
        yc = F.embedding_bag(idx, wc, off, mode=mode); yc.sum().backward()
        G.close(f"embedding_bag {mode} fwd", yg, yc, 1e-5)
        G.close(f"embedding_bag {mode} bwd", wg.grad, wc.grad, 1e-5)
    G.done()


def g_batchnorm():
    """The native kernels (cudnn/MIOpen off) and the default route (MIOpen for NCHW fp32/fp16) in training mode."""
    G = Group("batchnorm")
    for native in (True, False):
        torch.backends.cudnn.enabled = not native
        for (N, C, H, W) in ((2, 8, 65, 65), (1, 4, 127, 33), (2, 16, 64, 67), (4, 32, 8, 8), (2, 3, 64, 64),
                             (8, 64, 1, 3), (1, 320, 61, 67)):
            for dt in (torch.float32, torch.float16):
                for cl in (False, True):
                    x = torch.randn(N, C, H, W).to(dt) * 2 + 0.5
                    go = torch.randn(N, C, H, W).to(dt)
                    m = torch.nn.BatchNorm2d(C).to(dev)
                    with torch.no_grad():
                        m.weight.copy_(torch.randn(C)); m.bias.copy_(torch.randn(C))
                    mc = torch.nn.BatchNorm2d(C).double()
                    mc.load_state_dict(m.state_dict())
                    xg = x.to(dev)
                    xg = (xg.to(memory_format=torch.channels_last) if cl else xg).requires_grad_()
                    y = m(xg)
                    y.backward(go.to(dev))
                    xc = x.double().requires_grad_()
                    yc = mc(xc); yc.backward(go.double())
                    tol = 1e-4 if dt == torch.float32 else 1e-2
                    s = f"{'native' if native else 'default'} {dt} {'NHWC' if cl else 'NCHW'} {N}x{C}x{H}x{W}"
                    G.close(f"fwd {s}", y, yc, tol)
                    G.close(f"dx {s}", xg.grad, xc.grad, tol)
                    G.close(f"dw {s}", m.weight.grad, mc.weight.grad, tol * (N * H * W) ** 0.5)
                    G.close(f"db {s}", m.bias.grad, mc.bias.grad, tol * (N * H * W) ** 0.5)
                    G.close(f"running_mean {s}", m.running_mean, mc.running_mean, 1e-4)
                    G.close(f"running_var {s}", m.running_var, mc.running_var, 1e-3)
    torch.backends.cudnn.enabled = True
    G.done()


SIZES = (1, 2, 4, 33, 64, 65, 256, 257, 512, 513, 1024, 8194, 151936)


def data(n, dt, rows=3):
    if dt == torch.int64:
        return torch.randint(-50, 50, (rows, n))
    return (torch.randn(rows, n) * 10).to(dt)


def g_topk():
    G = Group("topk")
    for n in SIZES + (1 << 20,):
        for dt in (torch.float32, torch.float16, torch.int64):
            x = data(n, dt, 1 if n > 100000 else 3)
            for k in sorted({1, min(n, 2), min(n, 50), max(1, n // 2), n}):
                vg, ig = torch.topk(x.to(dev), k)
                vc, _ = torch.topk(x, k)
                G.check(f"n={n} k={k} {dt}", torch.equal(vg.cpu(), vc) and torch.equal(x.gather(-1, ig.cpu()), vc))
    G.done()


def g_kthvalue():
    G = Group("kthvalue")
    for n in SIZES:
        for dt in (torch.float32, torch.float16, torch.int64):
            x = data(n, dt)
            for k in sorted({1, max(1, n // 2), n}):
                vg, ig = torch.kthvalue(x.to(dev), k)
                vc, _ = torch.kthvalue(x, k)
                G.check(f"n={n} k={k} {dt}",
                        torch.equal(vg.cpu(), vc) and torch.equal(x.gather(-1, ig.cpu()[:, None])[:, 0], vc))
    G.done()


def g_median():
    G = Group("median")
    for n in SIZES:
        for dt in (torch.float32, torch.float16, torch.int64):
            x = data(n, dt)
            vg, ig = x.to(dev).median(-1)
            vc, _ = x.median(-1)
            G.check(f"n={n} {dt}", torch.equal(vg.cpu(), vc) and torch.equal(x.gather(-1, ig.cpu()[:, None])[:, 0], vc))
            G.check(f"n={n} {dt} whole", torch.equal(x.to(dev).median().cpu(), x.median()))
    G.done()


def g_mode():
    """The most frequent value: the GPU's value must occur as often as the CPU's (ties may pick another value)."""
    G = Group("mode")
    for n in SIZES:
        for dt in (torch.float32, torch.float16, torch.int64):
            x = torch.randint(-20, 20, (3, n)).to(dt)
            vg, ig = x.to(dev).mode(-1)
            vg, ig = vg.cpu(), ig.cpu()
            vc, _ = x.mode(-1)
            cnt_g = (x == vg[:, None]).sum(-1)
            cnt_c = (x == vc[:, None]).sum(-1)
            G.check(f"n={n} {dt}", torch.equal(cnt_g, cnt_c) and torch.equal(x.gather(-1, ig[:, None])[:, 0], vg))
    G.done()


GROUPS = {"reduce": g_reduce, "layernorm": g_layernorm, "groupnorm": g_groupnorm, "indexput": g_indexput,
          "embedding": g_embedding, "batchnorm": g_batchnorm, "topk": g_topk, "kthvalue": g_kthvalue,
          "median": g_median, "mode": g_mode}
if __name__ == "__main__":
    names = sys.argv[1:] or sys.exit("usage: warp_checks.py GROUP... (" + " ".join(GROUPS) + ")")
    for name in names:
        torch.manual_seed(0)
        try:
            GROUPS[name]()
        except Exception as e:
            total_bad += 1
            print(f"ERROR {name}: {type(e).__name__}: {str(e).splitlines()[0][:200]}", flush=True)
    sys.exit(1 if total_bad else 0)
