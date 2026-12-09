#!/bin/bash
# B6 test queue 1: 103 + 133 (dev library 103-133, scratch branch b6dev): every op of test-backend-ops against the
# CPU in four groups, the skipped-id MUL_MAT_ID set (headless only), then MUL_MAT perf at one column with the image's
# library and the dev library, alternating (GPU-bound op; the load is logged, quiet = load <= 4 at start and end).
. $LLAMA_TREE/migration/b6/lib.sh
L=${1:-103-133}
for g in 1:'^[A-E]' 2:'^F' 3:'^[G-M]' 4:'^[N-Z]'; do
  step t-$L-${g%%:*} 7200 bash -c 'dtbo "$1" "$2" -- -b ROCm0 -o "$3"' _ $L-${g%%:*} $L "${g#*:}"
done
desktop_up || GPU_RISKY=1 step t-$L-skipids 3600 bash -c 'dtbo "$1" "$2" -e B3_SKIP_IDS_MMVQ=1 -- -b ROCm0 -o MUL_MAT_ID' _ $L-skipids $L
for r in 1 2; do
  for lib in m1img $L; do
    step p-mmv-$lib-r$r 1800 bash -c 'dtbo "$1" "$2" -- perf -b ROCm0 -o MUL_MAT -p "n=1,"' _ p-mmv-$lib-r$r $lib
  done
done
echo "T1 $L DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
