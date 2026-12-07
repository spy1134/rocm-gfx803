#!/bin/bash
# B7 speed driver (headless host, load <= 4; every step waits for that itself). One variable per pair, two rounds
# alternating, llama-server through bench3 with the B6 gate's arguments (Gemma 4 and Qwen3.6 35B, list cache, the
# Ollama fit margin + 256 MiB), all on the B6 image with B7/libs/$LIB (default hip2) mounted over its libraries:
#  1. 151: GGML_SCHED_EARLY_HOST_INPUTS=0 against the default (same libraries).
#  2. 152: the image's libllama against B7's (same ggml libraries; Gemma only, the 35B has no expert scales).
#  3. B7 as a whole against the B6 image alone (b6b's libraries).
#  4. Op timings, test-backend-ops perf with one test binary per pair: the attention tile kernels at head sizes 64-512
#     (GGML_TBO_GCN4=perf), B7 against b6b and M1's image (133's rework); patch 100's list (GGML_TBO_GCN4=p100) with
#     M1's libggml-hip.so against b6b's, both run by b6b's test binary. Both libraries carry the same table (every
#     Q5_K/Q6_K width), so this pair checks the list's repeatability; migration/p100/run.sh compares the two tables.
#  5. Crossover of the prompt attention kernels against the reworked tile kernel (m1/xover.sh, XLIB = B7's library;
#     it carries the M1_GCN4_PROMPT_MIN_ROWS measuring switch), to check the lowered 129-131 bounds.
# Usage: setsid nohup migration/b7/speed.sh [LIB] > $B7/speed.out 2>&1 &   (ends "SPEED DONE"; reruns skip done steps)
. $LLAMA_TREE/migration/b7/lib.sh
LIB=${1:-hip2}
B6L=$REPO/workspace/scratch/rocm10/b6/libs
NOLL="-v $B7/libs/$LIB/libggml-base.so.1.0.0:/opt/b1/bin/libggml-base.so.1.0.0:ro -v $B7/libs/$LIB/libggml-hip.so:/opt/b1/bin/libggml-hip.so:ro"
export IMG=b6-ollama:b12734

for r in 1 2; do
  for v in on off; do
    X="$(dlib $LIB)"; [ $v = off ] && X="$X -e GGML_SCHED_EARLY_HOST_INPUTS=0"
    qstep s151-g-$v-$r 3600 env EXTRA_ENV="$X" bash -c 'benchm "$@"' _ s151-g-$v-$r 256 ollama+256 $GEMMA $GEMMA_ARGS $L
    qstep s151-q-$v-$r 3600 env EXTRA_ENV="$X" bash -c 'benchm "$@"' _ s151-q-$v-$r 256 ollama+256 $Q35 $Q35_ARGS $L
  done
  for v in b7 img; do
    X="$(dlib $LIB)"; [ $v = img ] && X="$NOLL"
    qstep s152-g-$v-$r 3600 env EXTRA_ENV="$X" bash -c 'benchm "$@"' _ s152-g-$v-$r 256 ollama+256 $GEMMA $GEMMA_ARGS $L
  done
  for v in b7 b6; do
    X="$(dlib $LIB)"; [ $v = b6 ] && X=""
    qstep sall-g-$v-$r 3600 env EXTRA_ENV="$X" bash -c 'benchm "$@"' _ sall-g-$v-$r 256 ollama+256 $GEMMA $GEMMA_ARGS $L
    qstep sall-q-$v-$r 3600 env EXTRA_ENV="$X" bash -c 'benchm "$@"' _ sall-q-$v-$r 256 ollama+256 $Q35 $Q35_ARGS $L
  done
done

# M1's libggml-hip.so with b6b's test binary, for patch 100 like for like
if [ ! -e "$B7/libs/m1-t6/libggml-hip.so" ]; then
  mkdir -p "$B7/libs/m1-t6"
  c=$(docker create m1-ollama:b12734) && docker cp "$c:/opt/b1/bin/libggml-hip.so" "$B7/libs/m1-t6/" && docker rm "$c" >/dev/null
  cp "$B6L/b6b/test-backend-ops" "$B7/libs/m1-t6/"
  [ -e "$B7/libs/b6b/libggml-hip.so" ] || { mkdir -p "$B7/libs/b6b"; cp "$B6L/b6b/libggml-hip.so" "$B6L/b6b/test-backend-ops" "$B7/libs/b6b/"; }
fi
for r in 1 2; do
  for lib in $LIB b6b; do
    qstep pfa-$lib-$r 3600 bash -c 'dtbo7 "$1" "$2" -e GGML_TBO_GCN4=perf -- perf -b ROCm0 -o FLASH_ATTN_EXT -p "hsk=(64|128|256|512)"' _ pfa-$lib-$r $lib
  done
  qstep pfa-m1img-$r 3600 bash -c 'IMG=m1-ollama:b12734 dtbo "$1" m1img -e GGML_TBO_GCN4=perf -- perf -b ROCm0 -o FLASH_ATTN_EXT -p "hsk=(64|128|256|512)"' _ pfa-m1img-$r
  for lib in m1-t6 b6b; do
    qstep p100-$lib-$r 3600 bash -c 'dtbo7 "$1" "$2" -e GGML_TBO_GCN4=p100 -- perf -b ROCm0 -o MUL_MAT' _ p100-$lib-$r $lib
  done
done

env XLIB=$B7/libs/$LIB "$D7/../m1/xover.sh"
echo "SPEED DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
