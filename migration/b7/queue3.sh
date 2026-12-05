#!/bin/bash
# B7 queue 3, correctness only: queue 2's 16-token-batch pair (Qwen3.6 35B, list cache) differed by a KL divergence of
# 3e-3, not the 1e-5 its header expected. Both sides against the CPU reference instead: the lowered 129-131 bounds and
# the reworked 133 change which fp16 kernel reads 3-47-row batches, so each side may differ from the other by more than
# either differs from the CPU. Pass = B7's libraries no further from the CPU than the B6 image's.
. $LLAMA_TREE/migration/b7/lib.sh
unset REF
LIB=${1:-hip2}
QL="-cmoe --moe-cache-mib 4400 $L"
step c16-q-b6 3600 env DENV="" BASE=q35-text $K c16-q-b6-gpu $Q35 $T/kld-text.txt 2 gpu -b 2048 -ub 16 $QL
step c16-q-$LIB 3600 env DENV="$(dlib $LIB)" BASE=q35-text $K c16-q-$LIB-gpu $Q35 $T/kld-text.txt 2 gpu -b 2048 -ub 16 $QL
step c512-q-$LIB 3600 env DENV="$(dlib $LIB)" BASE=q35-text $K c512-q-$LIB-gpu $Q35 $T/kld-text.txt 2 gpu -b 2048 $QL
echo "Q3 $LIB DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
