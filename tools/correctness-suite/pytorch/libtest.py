"""One torch library path per process, GPU against CPU. Usage: python3 libtest.py fft|stft|rand|vision|sparse"""
import sys, torch
torch.manual_seed(0)
dev = torch.device("cuda")
a = torch.arange(8.0, device=dev); assert float((a * 2).sum()) == 56.0, "preflight"
t = sys.argv[1]
bad = 0
def chk(name, g, c, tol):
    global bad
    g = g.detach().cpu(); c = c.detach().cpu()
    if torch.is_complex(g): g, c = torch.view_as_real(g), torch.view_as_real(c)
    e = ((g.double() - c.double()).abs().max() / (c.double().abs().max() + 1e-30)).item()
    ok = bool(e < tol)
    bad += not ok
    print(("ok   " if ok else "WRONG"), name, f"relerr={e:.2e}", flush=True)
if t == "fft":
    for n in (8, 64, 100, 128, 255, 256, 1000, 1024, 4096, 16384, 65536):
        x = torch.randn(4, n)
        chk(f"rfft n={n}", torch.fft.rfft(x.to(dev)), torch.fft.rfft(x), 1e-4)
        chk(f"fft  n={n}", torch.fft.fft(x.to(dev)), torch.fft.fft(x), 1e-4)
        chk(f"irfft n={n}", torch.fft.irfft(torch.fft.rfft(x.to(dev)), n=n), x, 1e-4)
    x = torch.randn(2, 3, 64, 96)
    chk("fft2 64x96", torch.fft.fft2(x.to(dev)), torch.fft.fft2(x), 1e-4)
elif t == "stft":
    x = torch.randn(2, 24000)
    for nfft, hop in ((512, 128), (1024, 256), (400, 160), (2048, 512)):
        w = torch.hann_window(nfft)
        chk(f"stft nfft={nfft} hop={hop}", torch.stft(x.to(dev), nfft, hop, window=w.to(dev), return_complex=True),
            torch.stft(x, nfft, hop, window=w, return_complex=True), 1e-4)
elif t == "rand":
    g = torch.Generator(device=dev); g.manual_seed(1)
    r = torch.rand(1_000_000, device=dev, generator=g).cpu(); n = torch.randn(1_000_000, device=dev).cpu()
    print("rand mean/std", float(r.mean()), float(r.std()), "(expect .5/.289); randn", float(n.mean()), float(n.std()))
    d = torch.nn.functional.dropout(torch.ones(1_000_000, device=dev), 0.5).cpu()
    print("dropout keep fraction", float((d > 0).float().mean()), "mean", float(d.mean()))
    p = torch.randperm(100000, device=dev).cpu(); print("randperm valid", bool(torch.equal(p.sort()[0], torch.arange(100000))))
    m = torch.multinomial(torch.ones(10, device=dev), 100000, replacement=True).cpu()
    print("multinomial counts spread", int(torch.bincount(m).min()), int(torch.bincount(m).max()), "(expect ~10000)")
elif t == "vision":
    import torchvision
    from torchvision.ops import nms, roi_align
    boxes = torch.rand(300, 4) * 100; boxes[:, 2:] += boxes[:, :2]; scores = torch.rand(300)
    kg = nms(boxes.to(dev), scores.to(dev), 0.5).cpu(); kc = nms(boxes, scores, 0.5)
    print("nms", "ok  " if torch.equal(kg, kc) else "WRONG", len(kg), len(kc), flush=True)
    feat = torch.randn(2, 16, 32, 32); rois = torch.tensor([[0, 2., 2., 20., 20.], [1, 5., 5., 30., 28.]])
    chk("roi_align", roi_align(feat.to(dev), rois.to(dev), 7, 1.0, 2), roi_align(feat, rois, 7, 1.0, 2), 1e-4)
elif t == "sparse":
    i = torch.randint(0, 50, (2, 400)); v = torch.randn(400, 8)
    s = torch.sparse_coo_tensor(i, v, (50, 50, 8))
    chk("coalesce dense 8", s.coalesce().to_dense(), s.coalesce().to_dense(), 1e-6) if False else None
    chk("sparse->dense", s.to(dev).to_dense(), s.to_dense(), 1e-5)
    d = torch.randn(50, 20); sp2 = torch.sparse_coo_tensor(i, torch.randn(400), (50, 50))
    chk("sparse.mm", torch.sparse.mm(sp2.to(dev), d.to(dev)), torch.sparse.mm(sp2, d), 1e-4)
    csr = sp2.coalesce().to_sparse_csr()
    chk("csr@dense", (csr.to(dev) @ d.to(dev)), csr @ d, 1e-4)
print("RESULT", t, "bad=", bad)
sys.exit(1 if bad else 0)
