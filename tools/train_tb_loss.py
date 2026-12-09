# train_tb_loss.py RUN_DIR: every scalar sd-scripts logged to TensorBoard under RUN_DIR/tb (per-step loss, average loss,
# learning rate), one row per step. Needs the tensorboard package, which the ComfyUI image has. The tqdm bar in
# train.log shows only the running average, so this is the per-step loss record.
import sys, glob, os
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
rows = {}
for f in sorted(glob.glob(os.path.join(sys.argv[1], "tb", "**", "events.out.tfevents.*"), recursive=True)):
    ea = EventAccumulator(f); ea.Reload()
    for tag in ea.Tags().get("scalars", []):
        for e in ea.Scalars(tag):
            rows.setdefault(e.step, {})[tag] = e.value
tags = sorted({t for r in rows.values() for t in r})
print("step " + " ".join(tags))
for s in sorted(rows):
    print(f"{s:4d} " + " ".join(f"{rows[s].get(t, float('nan')):.6g}" for t in tags))
