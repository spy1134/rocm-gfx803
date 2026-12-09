"""tiny.py CASE: one small PyTorch case on the card, for the first contact with a new build, one case per process.

A trapped wave on gfx8 ends the process (CWSR on) or resets the card (CWSR off), so the cases that could reach a
device assert run alone. Each prints one line "CASE name: ok|WRONG detail" and exits 1 if WRONG.

  avail     torch.cuda.is_available(), device name and arch, warp size seen by the host
  matmul    a 64x64 fp32 product against the CPU
  topk24    torch.topk on float32 [2, 4], k=2 (the warp merge-sort top-k path, slices <= 256)
  topk_s    torch.topk over slice sizes 1..256 (warp merge-sort path), fp32/fp16/int64, against the CPU
  sort_s    torch.sort over sizes 2..128 (warp merge-sort path), fp32/fp16/int64, values and indices
  sort16    torch.sort of 10,000 fp16 values (rocPRIM radix sort), values against the CPU
"""
import sys
import torch

torch.manual_seed(0)
case = sys.argv[1]
torch.cuda.set_per_process_memory_fraction(0.5)
bad = []


def same_topk(x, k, largest=True):
    vg, ig = torch.topk(x.cuda(), k, largest=largest)
    torch.cuda.synchronize()
    vc, _ = torch.topk(x, k, largest=largest)
    vg, ig = vg.cpu(), ig.cpu()
    return torch.equal(vg, vc) and torch.equal(x.gather(-1, ig), vg)


if case == "avail":
    ok = torch.cuda.is_available()
    p = torch.cuda.get_device_properties(0) if ok else None
    print(f"CASE avail: {'ok' if ok else 'WRONG'} {p.name if p else ''} {getattr(p, 'gcnArchName', '')} "
          f"warp_size={getattr(p, 'warp_size', '?')} torch {torch.__version__} hip {torch.version.hip}")
    sys.exit(0 if ok else 1)
if case == "matmul":
    a, b = torch.randn(64, 64), torch.randn(64, 64)
    g = (a.cuda() @ b.cuda()).cpu()
    e = ((g.double() - a.double() @ b.double()).abs().max()).item()
    if not e <= 1e-4:
        bad.append(f"err {e}")
elif case == "topk24":
    x = torch.randn(2, 4)
    if not same_topk(x, 2):
        bad.append("[2,4] k=2")
elif case == "topk_s":
    for n in list(range(1, 33)) + [33, 63, 64, 65, 100, 127, 128, 129, 200, 255, 256]:
        for dt in (torch.float32, torch.float16, torch.int64):
            x = (torch.randn(3, n) * 10).to(dt) if dt != torch.int64 else torch.randint(-50, 50, (3, n))
            for k in sorted({1, max(1, n // 2), n}):
                for largest in (True, False):
                    if not same_topk(x, k, largest):
                        bad.append(f"n={n} k={k} {dt} largest={largest}")
elif case == "sort_s":
    for n in list(range(2, 33)) + [33, 63, 64, 65, 100, 127, 128]:
        for dt in (torch.float32, torch.float16, torch.int64):
            x = (torch.randn(4, n) * 10).to(dt) if dt != torch.int64 else torch.randint(-50, 50, (4, n))
            for desc in (False, True):
                vg, ig = x.cuda().sort(dim=-1, descending=desc, stable=True)
                vc, ic = x.sort(dim=-1, descending=desc, stable=True)
                if not (torch.equal(vg.cpu(), vc) and torch.equal(ig.cpu(), ic)):
                    bad.append(f"n={n} {dt} desc={desc}")
elif case == "sort16":
    x = torch.randn(10000).half()
    vg = x.cuda().sort()[0].cpu()
    if not torch.equal(vg, x.sort()[0]):
        bad.append("values differ")
else:
    sys.exit(f"unknown case {case}")
torch.cuda.synchronize()
print(f"CASE {case}: {'ok' if not bad else 'WRONG'} {len(bad)} wrong {bad[:8]}")
sys.exit(1 if bad else 0)
