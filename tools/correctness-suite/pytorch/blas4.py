# blas4.py: fp32 and fp16 GEMM time and TFLOPS at five SD-sized shapes, with the largest relative difference of the
# fp16 result against fp32. A speed reference for the GEMM path (SGEMM shim and rocBLAS); not a pass/fail check.
import torch, statistics
import torch.nn.functional as F
dev='cuda'
shapes=[(2560,8192,320),(5120,2048,640),(640,2048,2560),(1280,512,5120),(10240,512,1280)]
def bench(fn, reps=20, warm=5):
    for _ in range(warm): fn()
    torch.cuda.synchronize()
    ts=[]
    for _ in range(reps):
        a=torch.cuda.Event(enable_timing=True); b=torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    return statistics.median(ts)
print(f"{'M,N,K':>20} {'fp32 ms':>9} {'fp32 TF':>8} {'fp16 ms':>9} {'fp16 TF':>8} {'fp16/fp32':>9}  maxrel(fp16 vs fp32)")
for (M,N,K) in shapes:
    torch.manual_seed(0)
    x=torch.randn(N,K,device=dev); w=torch.randn(M,K,device=dev)/K**0.5
    x16=x.half(); w16=w.half()
    o32=torch.empty(N,M,device=dev); o16=torch.empty(N,M,device=dev,dtype=torch.half)
    f32=lambda: torch.mm(x,w.t(),out=o32)
    f16=lambda: torch.mm(x16,w16.t(),out=o16)
    # both orders
    t32a=bench(f32); t16a=bench(f16); t16b=bench(f16); t32b=bench(f32)
    t32=(t32a+t32b)/2; t16=(t16a+t16b)/2
    fl=2*M*N*K
    ref=F.linear(x.double().cpu(),w.double().cpu())
    err=((o16.float().cpu().double()-ref).abs().max()/ref.abs().max()).item()
    print(f"{str((M,N,K)):>20} {t32:9.3f} {fl/t32/1e9:8.2f} {t16:9.3f} {fl/t16/1e9:8.2f} {t16/t32:9.2f}  {err:.2e}",flush=True)
