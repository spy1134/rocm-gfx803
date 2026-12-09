#!/bin/bash
# p100/e2e.sh: the narrower Q5_K/Q6_K table (run.sh's "narrow" libggml-hip.so) inside ov-ollama:b12734-r5 against the
# image's own library, end to end: (1) ov/check.sh (test-backend-ops MUL_MAT_ID, KL divergence default batch and
# -ub 48 / -ub 64, whose 48-64-token batches reach the Q6_K tiles the table changes), digits compared with the
# image's own run in ov/check (tag imgov); (2) the chat-length prompt set (ov/ab.sh, 3 rounds), image library and
# narrow library alternating, two runs each, both models. Output in $P1/p100/ (check/, out/); ends "E2E DONE".
P1=${P1:-$REPO/workspace/scratch/rocm10/p1}; O=$P1/p100
G=$REPO/workspace/gpu-step.sh; M=$LLAMA_TREE/migration/ov
IMG=ov-ollama:b12734-r5; NL="-v $O/libs/narrow/libggml-hip.so:/opt/b1/bin/libggml-hip.so:ro"
cd "$O" || exit 1; mkdir -p out
export OVOUT=$O
grep -q "OV CHECK DONE nar" check/summary.txt 2>/dev/null || IMG=$IMG NAMEPFX=p1 "$M/check.sh" nar - $NL
run() {  # LABEL MODEL [docker args]
  local l=$1 m=$2; shift 2; [ -e out/$l.done ] && return 0
  until awk '{exit !($1 <= 4)}' /proc/loadavg; do sleep 30; done
  CNAME=p1-srv-$l GPU_HEAVY=1 "$G" 2400 "$M/ab.sh" "$l" $IMG "$m" 3 - "$@" > out/$l.log 2>&1; local rc=$?
  docker rm -f p1-srv-$l >/dev/null 2>&1
  echo "$(date +%T) $l rc=$rc" | tee -a summary.txt
  [ $rc = 0 ] && touch out/$l.done
  if [ $rc = 75 ] || [ $rc = 76 ]; then echo "STOP rc=$rc" | tee -a summary.txt; exit $rc; fi
}
for m in q g; do
  run e2e-$m-cur-a $m
  # shellcheck disable=SC2086
  run e2e-$m-nar-a $m $NL
  # shellcheck disable=SC2086
  run e2e-$m-nar-b $m $NL
  run e2e-$m-cur-b $m
done
echo "E2E DONE $(date +%T)" | tee -a summary.txt
