# shim_equal.py OUT.pt: 46 fp32 GEMM results (mm, bmm with every transpose combination, addmm and baddbmm with
# alpha/beta) from fixed seeds, saved to OUT.pt. Two images give bit-identical files when the SGEMM shim and rocBLAS
# route the same shapes to the same kernels; compare two files with torch.equal per key.
import sys, torch
torch.manual_seed(1234)
out = {}
def mm(tag, M, K, N, ta, tb):
    a = torch.randn(K, M, device="cuda").t() if ta else torch.randn(M, K, device="cuda")
    b = torch.randn(N, K, device="cuda").t() if tb else torch.randn(K, N, device="cuda")
    out[f"{tag} mm {M}x{K}x{N} ta{int(ta)} tb{int(tb)}"] = (a @ b).cpu()
def bmm(tag, B, M, K, N, ta, tb):
    a = torch.randn(B, K, M, device="cuda").transpose(1, 2) if ta else torch.randn(B, M, K, device="cuda")
    b = torch.randn(B, N, K, device="cuda").transpose(1, 2) if tb else torch.randn(B, K, N, device="cuda")
    out[f"{tag} bmm {B}x{M}x{K}x{N} ta{int(ta)} tb{int(tb)}"] = torch.bmm(a, b).cpu()
for ta in (False, True):
    for tb in (False, True):
        for (M, K, N) in [(37, 29, 53), (1, 77, 1000), (64, 64, 64), (1000, 3, 17), (320, 2880, 4096), (512, 4608, 1024), (4100, 40, 33)]:
            mm("s", M, K, N, ta, tb)
        for (B, M, K, N) in [(8, 4096, 40, 256), (8, 77, 40, 300), (3, 17, 33, 19), (8, 256, 4096, 40)]:
            bmm("b", B, M, K, N, ta, tb)
c = torch.randn(300, 200, device="cuda"); a = torch.randn(300, 150, device="cuda"); b = torch.randn(150, 200, device="cuda")
out["addmm beta=0.5 alpha=2"] = torch.addmm(c, a, b, beta=0.5, alpha=2.0).cpu()
c = torch.randn(4, 90, 70, device="cuda"); a = torch.randn(4, 90, 60, device="cuda"); b = torch.randn(4, 60, 70, device="cuda")
out["baddbmm beta=0.7 alpha=0.3"] = torch.baddbmm(c, a, b, beta=0.7, alpha=0.3).cpu()
torch.save(out, sys.argv[1]); print(len(out), "results saved")
