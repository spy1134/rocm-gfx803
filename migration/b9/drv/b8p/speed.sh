#!/bin/bash
# B8p speed (154: MoE expert prefetch slots): llama-server end to end through bench3 with the B6/B7 gate's arguments
# (Gemma 4 and Qwen3.6 35B, list cache with all misses on the CPU, Ollama's fit margin + 256 MiB), the image's own
# binaries, prefetch with 3 slots (default), 2 slots and off, ROUNDS rounds alternating (default 2), peak VRAM
# sampled per step. Every step waits for load <= 4 and no desktop session itself (qstep).
# Usage: setsid nohup migration/b8p/speed.sh > $OUT/speed.out 2>&1 &   (ends "B8P SPEED DONE"; reruns skip done steps)
# IMG=b8pr4-ollama:b12734-r4 OUT=.../b8p/out-r4 selects the 10.2 image.
. $LLAMA_B12973_TREE/migration/b9/drv/b8p/lib8.sh
echo "$(date -Is) speed.sh: image $IMG $(imgid "$IMG")" >> "$SUM"
for r in $(seq "${ROUNDS:-2}"); do
  for v in on3 on2 off; do
    case $v in on3) X="" ;; on2) X="$TWO" ;; off) X="$OFF" ;; esac
    # shellcheck disable=SC2086
    qstep sp-g-$v-$r 3600 env EXTRA_ENV="$X" bash -c 'benchm "$@"' _ sp-g-$v-$r 256 ollama+256 $GEMMA $GEMMA_ARGS $L
    # shellcheck disable=SC2086
    qstep sp-q-$v-$r 3600 env EXTRA_ENV="$X" bash -c 'benchm "$@"' _ sp-q-$v-$r 256 ollama+256 $Q35 $Q35_ARGS $L
  done
done
echo "B8P SPEED DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
