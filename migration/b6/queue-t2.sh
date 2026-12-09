#!/bin/bash
# B6 test queue 2: dev library LIB (default b6a: 103, 133, 111, 113, 114, 115, 116 on the merged set) against the
# library BASELIB (default 103-133: 103 and 133 only). Correctness: every op of test-backend-ops in four groups, the
# skipped-id set and the masked-row set (headless only, GPU_RISKY). Bit identity of the fusions 111/113-116: the logits
# of one-token decodes (-ub 1, 2 chunks) of Qwen3.6 35B (list cache at a fixed budget, so both runs hold the same
# experts), Gemma 4 and Qwen3.5 9B with BASELIB written as a reference, then LIB compared against it (KLD 0 and equal
# perplexity = bit-identical).
. $LLAMA_TREE/migration/b6/lib.sh
LIB=${1:-b6a} BL=${2:-103-133}
for g in 1:'^[A-E]' 2:'^F' 3:'^[G-M]' 4:'^[N-Z]'; do
  step t-$LIB-${g%%:*} 7200 bash -c 'dtbo "$1" "$2" -- -b ROCm0 -o "$3"' _ $LIB-${g%%:*} $LIB "${g#*:}"
done
if ! desktop_up; then
  GPU_RISKY=1 step t-$LIB-skipids 3600 bash -c 'dtbo "$1" "$2" -e B3_SKIP_IDS_MMVQ=1 -- -b ROCm0 -o MUL_MAT_ID' _ $LIB-skipids $LIB
  GPU_RISKY=1 step t-$LIB-masked 7200 bash -c 'dtbo "$1" "$2" -e TBO_MASKED_ROWS=7 -e GGML_TBO_GCN4=eval -- -b ROCm0 -o FLASH_ATTN_EXT' _ $LIB-masked $LIB
fi
export REF=$B6/ref; mkdir -p "$REF"
lv() { echo "-v $B6/libs/$1/libggml-hip.so:/opt/b1/bin/libggml-hip.so:ro"; }
QL="-cmoe --moe-cache-mib 4400 $L"
GL="-cmoe --moe-cache-mib 3500 $L"
step bid-q-$BL  3600 env DENV="$(lv $BL)"  $K bid-q-$BL  $Q35 $T/kld-text.txt 2 gpubase -b 2048 -ub 1 $QL
step bid-q-$LIB 3600 env DENV="$(lv $LIB)" BASE=bid-q-$BL $K bid-q-$LIB-gpu $Q35 $T/kld-text.txt 2 gpu -b 2048 -ub 1 $QL
step bid-g-$BL  3600 env DENV="$(lv $BL)"  $K bid-g-$BL  $GEMMA $T/chat-text.txt 2 gpubase -b 2048 -ub 1 $GL
step bid-g-$LIB 3600 env DENV="$(lv $LIB)" BASE=bid-g-$BL $K bid-g-$LIB-gpu $GEMMA $T/chat-text.txt 2 gpu -b 2048 -ub 1 $GL
step bid-d9-$BL  3600 env DENV="$(lv $BL)"  $K bid-d9-$BL  $Q9 $T/kld-text.txt 1 gpubase -b 2048 -ub 1
step bid-d9-$LIB 3600 env DENV="$(lv $LIB)" BASE=bid-d9-$BL $K bid-d9-$LIB-gpu $Q9 $T/kld-text.txt 1 gpu -b 2048 -ub 1
echo "T2 $LIB DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
