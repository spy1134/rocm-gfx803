# train_steps.py TRAIN_LOG... : from sd-scripts' tqdm lines in a gfx803-train log, the elapsed time and running average
# loss (avr_loss) at each of the 20 steps, and the steady-state seconds per step between steps 10 and 20. The first
# steps include MIOpen's kernel search and are not a speed figure.
import re, sys
for p in sys.argv[1:]:
    first, loss = {}, {}
    for m in re.finditer(r"(\d+)/20 \[(\d+):(\d+)(?::(\d+))?<[^\]]*avr_loss=([0-9.na]+)", open(p, errors="replace").read()):
        n = int(m.group(1)); a, b, c = m.group(2), m.group(3), m.group(4)
        t = int(a) * 60 + int(b) if c is None else int(a) * 3600 + int(b) * 60 + int(c)
        first.setdefault(n, t); loss[n] = m.group(5)
    print(f"{p}:")
    for n in sorted(loss):
        print(f"  step {n:2d}  elapsed {first[n]:4d} s  avr_loss {loss[n]}")
    if 10 in first and 20 in first:
        print(f"  {(first[20] - first[10]) / 10:.2f} s/step (steps 10-20), final avr_loss {loss[20]}")
    else:
        print("  incomplete", sorted(first)[-3:])
