#!/bin/bash
# B7 queue 1: patch 151 (the scheduler copies a split's host inputs right after the part of the split that writes them)
# is a reordering on the stream, so the logits must be bit-identical with it off (GGML_SCHED_EARLY_HOST_INPUTS=0) and
# on, with the same library (B7/libs/sched: the B6 image's sources plus 151). One-token decodes of Gemma 4 and
# Qwen3.6 35B with the list cache at a fixed budget (the cached experts on the card, the others on the CPU: the split
# that 151 cuts), and Qwen3.6 35B at 16-token batches (every routed expert on the CPU). KL divergence 0 and equal
# perplexity = bit-identical. Correctness only: no timing is read from these runs.
. $LLAMA_TREE/migration/b7/lib.sh
export REF=$B7/ref
LIB=${1:-sched}
QL="-cmoe --moe-cache-mib 4400 $L"
GL="-cmoe --moe-cache-mib 3500 $L"
OFF="-e GGML_SCHED_EARLY_HOST_INPUTS=0"
step s0-g 3600 env DENV="$(dlib $LIB) $OFF" $K s0-g $GEMMA $T/chat-text.txt 2 gpubase -b 2048 -ub 1 $GL
step s1-g 3600 env DENV="$(dlib $LIB)" BASE=s0-g $K s1-g-gpu $GEMMA $T/chat-text.txt 2 gpu -b 2048 -ub 1 $GL
step s0-q 3600 env DENV="$(dlib $LIB) $OFF" $K s0-q $Q35 $T/kld-text.txt 2 gpubase -b 2048 -ub 1 $QL
step s1-q 3600 env DENV="$(dlib $LIB)" BASE=s0-q $K s1-q-gpu $Q35 $T/kld-text.txt 2 gpu -b 2048 -ub 1 $QL
step s0-q16 3600 env DENV="$(dlib $LIB) $OFF" $K s0-q16 $Q35 $T/kld-text.txt 2 gpubase -b 2048 -ub 16 $QL
step s1-q16 3600 env DENV="$(dlib $LIB)" BASE=s0-q16 $K s1-q16-gpu $Q35 $T/kld-text.txt 2 gpu -b 2048 -ub 16 $QL
echo "Q1 $LIB DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
