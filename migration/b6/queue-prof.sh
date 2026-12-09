#!/bin/bash
# B6 card queue: generation profiles of the M1 image (Gemma 4, Qwen3.6 35B, Qwen3.5 9B) and of the B6 image for the
# 9B, whose token runs whole on the card. Profiles, not speed figures: they run under any load.
. $LLAMA_TREE/migration/m1/lib.sh
export OUT=$REPO/workspace/scratch/rocm10/b6/out SUM=$REPO/workspace/scratch/rocm10/b6/out/summary.txt
D=$LLAMA_TREE/migration/b6
step prof-g-m1   2400 "$D/prof.sh" g-m1 gemma
step prof-q-m1   2400 "$D/prof.sh" q-m1 q35
step prof-q9-m1  2400 "$D/prof.sh" q9-m1 q9
step prof-q9-b6  2400 env IMG=b6-ollama:b12734 "$D/prof.sh" q9-b6 q9
echo "PROF QUEUE DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
