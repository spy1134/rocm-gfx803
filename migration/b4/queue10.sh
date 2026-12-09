#!/bin/bash
# B4 card queue 10, speed steps on a quiet host only: 137 at the token counts it pads, over several dense weight
# shapes (final set with and without 137, two rounds alternating), then the final-set comparison on Qwen3.6 35B
# with every expert in RAM again (the first one, m-q35b-r1, ran at load 5-20).
M=$(dirname "$(readlink -f "$0")")
. "$M/lib.sh"; . "$M/bench-lib.sh"
O=$R/ollama
waitlong() {
  local end=$(( $(date +%s) + ${WAITH:-10} * 3600 )) ok=0
  while [ "$(date +%s)" -lt $end ]; do
    if quiet; then ok=$((ok+1)); [ $ok -ge 8 ] && return 0; else ok=0; fi
    sleep 15
  done
  echo "$(date +%T) NOT RUN $1: host load stayed above 4 for ${WAITH:-10} h" | tee -a "$SUM"; exit 1
}
# step() removes every b4s-* container after its step, so two B4 queues must not run at once: wait for queue 9.
while kill -0 "$(cat "$B/queue9.pid")" 2>/dev/null; do sleep 30; done
waitlong m-perf137
SECS=1800 WAITQ=0 "$M/multi.sh" perf137 "no137b full2 no137b full2" \
  "cp /libs/test-backend-ops-b4p137 ./tbo4 && GGML_TBO_B4=perf137 ./tbo4 perf -b ROCm0 -o MUL_MAT" || exit $?
waitlong m-q35c
LB="./llama-bench -fa 1 -ctk q8_0 -ctv q8_0 -n 0 -r 3 -o md"
SECS=5400 WAITQ=0 "$M/multi.sh" q35c "full2 no137b no127b 117 100only" \
  "$LB -m $O/$Q35 -ngl 99 -ncmoe 99 -p 2048 -b 2048 -ub 2048 && $LB -m $O/$Q35 -ngl 99 -ncmoe 99 -p 512 -b 512 -ub 512 && $LB -m $O/$Q35 -ngl 99 -ncmoe 99 -p 752 -b 752 -ub 752" || exit $?
echo "QUEUE10 DONE"
