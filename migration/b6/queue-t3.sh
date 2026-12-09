#!/bin/bash
# B6 test queue 3: correctness of dev library LIB (default b6b: every B6 port) against the CPU backend, every op of
# test-backend-ops in four groups. No model is loaded, so it may run beside a desktop session.
. $LLAMA_TREE/migration/b6/lib.sh
LIB=${1:-b6b}
for g in 1:'^[A-E]' 2:'^F' 3:'^[G-M]' 4:'^[N-Z]'; do
  GPU_HEAVY=0 step t-$LIB-${g%%:*} 7200 bash -c 'dtbo "$1" "$2" -- -b ROCm0 -o "$3"' _ $LIB-${g%%:*} $LIB "${g#*:}"
done
echo "T3 $LIB DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
