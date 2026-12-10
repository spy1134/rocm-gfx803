"""audio_check.py: torchaudio's GPU operators on the card against the CPU, and what its file I/O needs.

  lfilter       torchaudio.functional.lfilter (the HIP IIR kernel) on a batch of signals, float32 and float64
  forced_align  torchaudio.functional.forced_align (HIP kernel) against the CPU path
  io            whether torchaudio.load works in this image (it needs torchcodec); reported, not counted

Exit 1 if a GPU result differs from the CPU beyond its tolerance.
"""
import sys
import torch
import torchaudio
import torchaudio.functional as AF

torch.manual_seed(0)
bad = 0


def report(label, ok, detail=""):
    global bad
    bad += not ok
    print(f"{'ok   ' if ok else 'WRONG'} {label} {detail}", flush=True)


print("torchaudio", torchaudio.__version__)
for dt, tol in ((torch.float32, 1e-4), (torch.float64, 1e-10)):
    x = torch.randn(4, 2, 16000, dtype=dt) * 0.3
    b = torch.tensor([0.0675, 0.1349, 0.0675], dtype=dt)
    a = torch.tensor([1.0, -1.1430, 0.4128], dtype=dt)
    g = AF.lfilter(x.cuda(), a.cuda(), b.cuda(), clamp=False).cpu()
    c = AF.lfilter(x, a, b, clamp=False)
    e = (g - c).abs().max().item()
    report(f"lfilter {dt}", e <= tol, f"max abs err {e:.2e}")

T, C = 200, 30
log_probs = torch.randn(1, T, C).log_softmax(-1)
targets = torch.randint(1, C, (1, 60), dtype=torch.int32)
ag, sg = AF.forced_align(log_probs.cuda(), targets.cuda(), blank=0)
ac, sc = AF.forced_align(log_probs, targets, blank=0)
report("forced_align alignment", torch.equal(ag.cpu(), ac))
report("forced_align scores", bool((sg.cpu() - sc).abs().max() <= 1e-4))

try:
    import os, tempfile
    path = os.path.join(tempfile.mkdtemp(), "x.wav")
    torchaudio.save(path, torch.zeros(1, 160), 16000)
    torchaudio.load(path)
    print("io: torchaudio.save/load work")
except Exception as e:
    print("io: torchaudio.save/load unavailable:", type(e).__name__, str(e).splitlines()[0][:160])
print(f"RESULT audio_check: {bad} wrong")
sys.exit(1 if bad else 0)
