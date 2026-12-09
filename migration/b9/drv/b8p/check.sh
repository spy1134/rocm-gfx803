#!/bin/bash
# B8p correctness on the card (154: MoE expert prefetch slots). Correctness only, no timing.
#  1. test-backend-ops MUL_MAT_ID and MUL_MAT on the image's own binary (the scheduler is not in these tests; they
#     confirm the image's HIP library against B7's counts).
#  2. KL divergence against the CPU (b1/ref) at the default batch (2048-token chunks, 512-token ubatches: Gemma 4 and
#     Qwen3.6 35B read their host experts through the prefetch), prefetch on (3 slots), 2 slots and off; off is B7's
#     path, so all three must give the same digits (the copy path changes, not the computation). Gemma 4's 704-wide
#     Q5_0/Q8_0 down projections sit in the slots: stale padding would show as NaN.
#  3. Gemma 4 one-token batches (no prefetch: one token uses only 8 experts) against B7's figure.
# Usage: setsid nohup migration/b8p/check.sh > $OUT/check.out 2>&1 &   (ends "B8P CHECK DONE"; reruns skip done steps)
. $LLAMA_B12973_TREE/migration/b9/drv/b8p/lib8.sh
TAG=${TAG:-b8p}
echo "$(date -Is) check.sh: image $IMG $(imgid "$IMG")" >> "$SUM"
# shellcheck disable=SC2086
{
GPU_HEAVY=0 step tbo-mmid 7200 bash -c 'tbo mmid -- -b ROCm0 -o MUL_MAT_ID'
GPU_HEAVY=0 step tbo-mm   7200 bash -c 'tbo mm -- -b ROCm0 -o MUL_MAT'
step kld-g-def-on   3600 env FITT=2200 BASE=gemma-chat $K gemma-chat-gpu-$TAG-on $GEMMA $T/chat-text.txt 6 gpu $L
step kld-g-def-off  3600 env FITT=2200 BASE=gemma-chat DENV="$OFF" $K gemma-chat-gpu-$TAG-off $GEMMA $T/chat-text.txt 6 gpu $L
step kld-g-def-two  3600 env FITT=2200 BASE=gemma-chat DENV="$TWO" $K gemma-chat-gpu-$TAG-two $GEMMA $T/chat-text.txt 6 gpu $L
step kld-q-def-on   3600 env BASE=q35-text $K q35-text-gpu-$TAG-on $Q35 $T/kld-text.txt 2 gpu $L
step kld-q-def-off  3600 env BASE=q35-text DENV="$OFF" $K q35-text-gpu-$TAG-off $Q35 $T/kld-text.txt 2 gpu $L
step kld-q-def-two  3600 env BASE=q35-text DENV="$TWO" $K q35-text-gpu-$TAG-two $Q35 $T/kld-text.txt 2 gpu $L
step kld-g-ub1-on   5400 env FITT=2200 BASE=gemma-chat $K gemma-chat-gpu-ub1-$TAG-on $GEMMA $T/chat-text.txt 6 gpu -b 2048 -ub 1 $L
}
for f in "$OUT"/kld-*-$TAG-*.txt; do grep -c 'MoE expert prefetch disabled' "$f" | sed "s|^|$(basename "$f"): prefetch-disabled warnings |"; done | tee -a "$SUM"
echo "B8P CHECK DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
