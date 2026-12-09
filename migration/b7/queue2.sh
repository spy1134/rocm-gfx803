#!/bin/bash
# B7 queue 2, correctness only, no timing: the HIP and graph changes of B7/libs/LIB (default hip2: 133 reworked for
# the attention tile kernels, the lowered 129-131 bounds, 151, 152).
#  - test-backend-ops against the CPU: FLASH_ATTN_EXT (stock cases, then the gfx803 kernel cases of the M1 test
#    patch, GGML_TBO_GCN4=eval), MUL_MAT_ID, GET_ROWS, MUL; the masked-row set last (GPU_RISKY: headless only).
#  - 152 is a reordering of the same products: the image's libllama against B7's (both with LIB's ggml) must give
#    bit-identical logits at one-token decodes with the list cache at a fixed budget (Gemma 4, the model with
#    per-expert scales). KL divergence 0 and equal perplexity = bit-identical.
#  - the lowered bounds send 3-47-row batches to the prompt kernels: Qwen3.6 35B at 16-token batches against the B6
#    image's own logits (tile kernel there), both with the list cache. Two fp16 kernels reading the same batch differ
#    by about as much as each differs from the CPU, so this pair is not a pass/fail test: queue3.sh compares both
#    sides with the CPU reference.
#  - rocprof traces of llama-server (b6/profsrv.sh) with LIB, Gemma 4 and Qwen3.6 35B: the order of the copies.
. $LLAMA_TREE/migration/b7/lib.sh
export REF=$B7/ref
LIB=${1:-hip2}
QL="-cmoe --moe-cache-mib 4400 $L"
GL="-cmoe --moe-cache-mib 3500 $L"
NOLL="-v $B7/libs/$LIB/libggml-base.so.1.0.0:/opt/b1/bin/libggml-base.so.1.0.0:ro -v $B7/libs/$LIB/libggml-hip.so:/opt/b1/bin/libggml-hip.so:ro"
step t-fa-$LIB 3600 bash -c 'dtbo7 "$1" "$2" -- test -b ROCm0 -o FLASH_ATTN_EXT' _ fa-$LIB $LIB
step t-fae-$LIB 3600 bash -c 'dtbo7 "$1" "$2" -e GGML_TBO_GCN4=eval -- test -b ROCm0 -o FLASH_ATTN_EXT' _ fae-$LIB $LIB
step t-mmid-$LIB 3600 bash -c 'dtbo7 "$1" "$2" -- test -b ROCm0 -o MUL_MAT_ID' _ mmid-$LIB $LIB
step t-getrows-$LIB 1800 bash -c 'dtbo7 "$1" "$2" -- test -b ROCm0 -o GET_ROWS' _ getrows-$LIB $LIB
step t-mul-$LIB 1800 bash -c 'dtbo7 "$1" "$2" -- test -b ROCm0 -o MUL' _ mul-$LIB $LIB
step k152-g0 3600 env DENV="$NOLL" $K k152-g0 $GEMMA $T/chat-text.txt 2 gpubase -b 2048 -ub 1 $GL
step k152-g1 3600 env DENV="$(dlib $LIB)" BASE=k152-g0 $K k152-g1-gpu $GEMMA $T/chat-text.txt 2 gpu -b 2048 -ub 1 $GL
step k16-q0 3600 env DENV="" $K k16-q0 $Q35 $T/kld-text.txt 2 gpubase -b 2048 -ub 16 $QL
step k16-q1 3600 env DENV="$(dlib $LIB)" BASE=k16-q0 $K k16-q1-gpu $Q35 $T/kld-text.txt 2 gpu -b 2048 -ub 16 $QL
# where the CPU split's input copies sit in the stream (ordering only; under load the times mean nothing)
step ps-g-$LIB 2400 env DENV="$(dlib $LIB)" EXTRA_FIT=256 "$D6/profsrv.sh" g-$LIB b6-ollama:b12734 /opt/b1/bin/llama-server gemma $L
step ps-q-$LIB 2400 env DENV="$(dlib $LIB)" EXTRA_FIT=256 "$D6/profsrv.sh" q-$LIB b6-ollama:b12734 /opt/b1/bin/llama-server q35 $L
GPU_RISKY=1 step t-masked-$LIB 3600 bash -c 'dtbo7 "$1" "$2" -e GGML_TBO_GCN4=eval -e TBO_MASKED_ROWS=7 -- test -b ROCm0 -o FLASH_ATTN_EXT' _ masked-$LIB $LIB
echo "Q2 $LIB DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
