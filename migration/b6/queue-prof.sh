#!/bin/bash
# B6 card queue: generation profiles of the merged image (Gemma 4, Qwen3.6 35B, Qwen3.8 27B) and of B1's image for
# the 27B (layer placement and profile, to place its 9% loss). Profiles, not speed figures: they run under any load.
. $LLAMA_TREE/migration/m1/lib.sh
export OUT=$REPO/workspace/scratch/rocm10/b6/out SUM=$REPO/workspace/scratch/rocm10/b6/out/summary.txt
D=$LLAMA_TREE/migration/b6
step prof-g-m1   2400 "$D/prof.sh" g-m1 gemma
step prof-q-m1   2400 "$D/prof.sh" q-m1 q35
step prof-q38-m1 3600 "$D/prof.sh" q38-m1 q38
step prof-q38-b1 3600 env IMG=b1-ollama:b12734 "$D/prof.sh" q38-b1 q38
step prof-q38-b4 3600 env IMG=b4-ollama:b12734 "$D/prof.sh" q38-b4 q38
echo "PROF QUEUE DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
