#!/bin/bash
# imgcheck.sh: ov-ollama:b12734-r5 (patch 155 built in) against the dev-library digits: check.sh with the image's own
# libraries, then the chat-length set (3 rounds) for both models. Ends "IMGCHECK DONE" in out/summary.txt.
S=${OVOUT:-$REPO/workspace/scratch/rocm10/ov}; G=$REPO/workspace/gpu-step.sh
M=$LLAMA_B12973_TREE/migration/b9/drv/ov
cd "$S" || exit 1
IMG=ov-ollama:b12734-r5 "$M/check.sh" imgov - || true
for m in q g; do
  l=img-$m-ov; [ -e out/$l.json ] && continue
  until awk '{exit !($1 <= 4)}' /proc/loadavg; do sleep 30; done
  GPU_HEAVY=1 "$G" 2400 "$M/ab.sh" "$l" ov-ollama:b12734-r5 $m 3 - > out/$l.log 2>&1; rc=$?
  docker rm -f ov-srv >/dev/null 2>&1
  echo "$(date +%T) $l rc=$rc" | tee -a out/summary.txt
  if [ $rc = 75 ] || [ $rc = 76 ]; then echo "STOP rc=$rc" | tee -a out/summary.txt; exit $rc; fi
done
echo "IMGCHECK DONE $(date +%T)" | tee -a out/summary.txt
