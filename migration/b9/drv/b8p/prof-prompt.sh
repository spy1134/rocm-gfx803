#!/bin/bash
# B8p card queue: where the prompt time of the MoE gate models goes on the shipped 6.4.4 stack and on B7 (6.4.4 base,
# b12734 + the ported set), headless, load <= 4 (qstep waits for both; a desktop session that appears ends the step and
# it is redone). Every step: one llama-server container through workspace/gpu-step.sh (run.sh).
#  1. Timing, no profiler, two rounds alternating: pp.py's long prompts (2k x2, 8k x2 after a 2k warm-up) on
#     - old       the shipped image as Ollama runs it (expert prefetch 108/126/143 on, 3 slots),
#     - oldnopf   the same with GGML_SCHED_EXPERT_PREFETCH=0 (copies on the compute stream, as b12734 does them),
#     - b7        B7's libraries on the B6 image,
#     and once oldpf2 (GGML_SCHED_PREFETCH_SLOTS=2, the VRAM-saving setting).
#  2. rocprof --hip-trace of old, oldnopf and b7 (2k warm-up, one 2k, one 8k), cut per request and per ubatch by
#     pseg.py (OUT/prof/LABEL/pseg.txt).
#  3. ptable.py: the timing table (OUT/table.txt).
# Start (from anywhere; ~2 h of card time plus the waits):
#   setsid nohup $LLAMA_B12973_TREE/migration/b9/drv/b8p/prof-prompt.sh \
#     > $REPO/workspace/scratch/rocm10/prompt/queue.out 2>&1 &
# Ends with "B8P DONE" in OUT/summary.txt; a rerun skips finished steps (OUT/NAME.done).
. $LLAMA_B12973_TREE/migration/b9/drv/b8p/lib.sh
FAILS=0
U="p2k:0,p2k:1,p2k:2,p8k:1,p8k:2"
for r in 1 2; do
  for m in gemma q35; do
    qstep u-old-$m-$r 3600 "$D8/run.sh" u-old-$m-$r old $m 0 "$U"
    qstep u-oldnopf-$m-$r 3600 env EXTRA_ENV="-e GGML_SCHED_EXPERT_PREFETCH=0" "$D8/run.sh" u-oldnopf-$m-$r old $m 0 "$U"
    qstep u-b7-$m-$r 3600 "$D8/run.sh" u-b7-$m-$r b7 $m 0 "$U"
    [ $r = 1 ] && qstep u-oldpf2-$m-1 3600 env EXTRA_ENV="-e GGML_SCHED_PREFETCH_SLOTS=2" "$D8/run.sh" u-oldpf2-$m-1 old $m 0 "$U"
  done
done
T="p2k:0,p2k:1,p8k:1"
for m in gemma q35; do
  qstep p-old-$m 3600 "$D8/run.sh" p-old-$m old $m 1 "$T"
  qstep p-oldnopf-$m 3600 env EXTRA_ENV="-e GGML_SCHED_EXPERT_PREFETCH=0" "$D8/run.sh" p-oldnopf-$m old $m 1 "$T"
  qstep p-b7-$m 3600 "$D8/run.sh" p-b7-$m b7 $m 1 "$T"
done
python3 "$D8/ptable.py" "$OUT" > "$OUT/table.txt" 2>&1
cat "$OUT/table.txt"
echo "B8P DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
