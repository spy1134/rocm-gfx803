# eigh_batched_check.py [N [BATCH [CALLS]]]: batched fp32 torch.linalg.eigh on one fixed batch of symmetric N x N
# matrices, CALLS times, residual |A v - v w| per matrix. rocSOLVER's divide-and-conquer merge reads a GEMM result in
# the next dispatch; without the CLR fix's CS_PARTIAL_FLUSH the last matrices of the batch come back wrong in a
# quarter to three quarters of calls. A correct stack prints bad=0.
import torch, sys, os
n = int(sys.argv[1]) if len(sys.argv)>1 else 33
B = int(sys.argv[2]) if len(sys.argv)>2 else 4
calls = int(sys.argv[3]) if len(sys.argv)>3 else 30
torch.manual_seed(0)
a = torch.randn(B,n,n); a = ((a+a.mT)/2).cuda()
bad = 0; worst = 0.0; badidx = {}
for i in range(calls):
    w, v = torch.linalg.eigh(a)
    r = (a@v - v*w.unsqueeze(-2)).abs().amax(dim=(-1,-2)).cpu()
    # "not <=" so that a NaN residual counts as bad.
    off = ~(r <= 2e-4)
    for j in range(B):
        if off[j]:
            badidx[j] = badidx.get(j,0)+1
    if off.any(): bad += 1
    worst = max(worst, r.max().item()) if not r.isnan().any() else float("nan")
print(f"n={n} B={B} calls={calls} bad={bad} worst={worst:.3g} badidx={badidx}")
