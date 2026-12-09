#!/bin/bash
# final.sh LIBDIR [docker -e args...]: the gate for the chosen libraries against the R5 image's own.
#  1. correctness (check.sh): test-backend-ops MUL_MAT_ID, KL divergence default batch and below the prefetch
#     threshold, for the image (reference digits) and LIBDIR
#  2. speed: chat-length set (3 rounds) + the bench set (greedy 256-token texts with generation speed, 2k and 8k
#     prompts), image and LIBDIR alternating, two passes, 35B then Gemma
# Ends "FINAL DONE" in out/summary.txt.
S=${OVOUT:-$REPO/workspace/scratch/rocm10/ov}; G=$REPO/workspace/gpu-step.sh
cd "$S" || exit 1
M=$LLAMA_B12973_TREE/migration/b9/drv/ov
L=$1; shift
I=${IMG:-b8pr5-ollama:b12734-r5}
$M/check.sh img - || true
$M/check.sh new "$L" "$@" || true
grep -q "OV CHECK DONE new" check/summary.txt || { echo "STOP check" | tee -a out/summary.txt; exit 1; }
run() {  # LABEL MODEL LIB ENV...
  local l=$1; [ -e out/$l.json ] && return 0
  until awk '{exit !($1 <= 4)}' /proc/loadavg; do sleep 30; done
  BENCH=1 GPU_HEAVY=1 "$G" 2400 "$M/ab.sh" "$l" $I "$2" 3 "$3" "${@:4}" > out/$l.log 2>&1; local rc=$?
  docker rm -f ov-srv >/dev/null 2>&1
  echo "$(date +%T) $l rc=$rc" | tee -a out/summary.txt
  if [ $rc = 75 ] || [ $rc = 76 ]; then echo "STOP rc=$rc" | tee -a out/summary.txt; exit $rc; fi
}
for m in q g; do
  run fin-$m-img-a $m -
  run fin-$m-new-a $m "$L" "$@"
  run fin-$m-new-b $m "$L" "$@"
  run fin-$m-img-b $m -
done
echo "FINAL DONE $(date +%T)" | tee -a out/summary.txt
