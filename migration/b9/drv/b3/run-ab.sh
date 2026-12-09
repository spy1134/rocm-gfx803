#!/bin/bash
# run-ab.sh: expert placement A/B on the B3 build, Gemma 4 26B :64k and Qwen3.6 35B :32k with Ollama 0.40.19's
# arguments and start-ollama.sh's fit margin, the llmbench set (BASELINE.md's), one server start per variant:
#   fit, up05 (only with ALL=1; B2 and B1 measured them with the same set, s149 and run-cache2)
#           fit: llama-server's fit alone (whole layers of experts on the card); up05: -cmoe, upstream's cache at the
#           baseline's hot budget, CPU share 0.5, no list
#   dyn     -cmoe, the cache filled from the hot list at the start, CPU share 1, upstream's per-lookup plan
#           (LLAMA_MOE_CACHE_DYNAMIC=1, a measurement switch of the scratch build)
#   fixed   -cmoe, the cache filled from the hot list, CPU share 1, fixed one-token lookups (no read-back, -1 skipped)
# SHORT=1 (default here): the six greedy prompts only. Every run logs the HIP pool's new buffers (B3_POOL_TRACE, measurement only) for the VRAM trace.
export IMG=b2-ollama:b12734  # the scratch build's binaries are mounted over the image's /opt/b1/bin
. $LLAMA_B12973_TREE/migration/b9/drv/b3/lib.sh
. $LLAMA_B12973_TREE/migration/b9/drv/b3/bench-lib.sh
export BIN=${BIN:-$B/bin-ab1}
export SHORT=${SHORT:-1}  # the six greedy prompts only; the long prompts run in run-v2.sh
GB=${GB:-3524} QB=${QB:-4452}
T="-e B3_POOL_TRACE=1"
# shellcheck disable=SC2086
{
qstep ab-g-fixed 3600 env EXTRA_ENV="$T" bash -c 'bench3 "$@"' _ ab-g-fixed 256 $GEMMA $GEMMA_ARGS -cmoe --moe-cache-mib $GB --moe-cache-cpu-share 1 --moe-cache-list $HOT
qstep ab-g-dyn   3600 env EXTRA_ENV="$T -e LLAMA_MOE_CACHE_DYNAMIC=1" bash -c 'bench3 "$@"' _ ab-g-dyn 256 $GEMMA $GEMMA_ARGS -cmoe --moe-cache-mib $GB --moe-cache-cpu-share 1 --moe-cache-list $HOT
[ "${ALL:-0}" = 1 ] && qstep ab-g-fit   3600 env EXTRA_ENV="$T" bash -c 'bench3 "$@"' _ ab-g-fit 256 $GEMMA $GEMMA_ARGS
[ "${ALL:-0}" = 1 ] && qstep ab-g-up05  3600 env EXTRA_ENV="$T" bash -c 'bench3 "$@"' _ ab-g-up05 256 $GEMMA $GEMMA_ARGS -cmoe --moe-cache-mib $GB --moe-cache-cpu-share 0.5
qstep ab-q-fixed 3600 env EXTRA_ENV="$T" bash -c 'bench3 "$@"' _ ab-q-fixed 256 $Q35 $Q35_ARGS -cmoe --moe-cache-mib $QB --moe-cache-cpu-share 1 --moe-cache-list $HOT
qstep ab-q-dyn   3600 env EXTRA_ENV="$T -e LLAMA_MOE_CACHE_DYNAMIC=1" bash -c 'bench3 "$@"' _ ab-q-dyn 256 $Q35 $Q35_ARGS -cmoe --moe-cache-mib $QB --moe-cache-cpu-share 1 --moe-cache-list $HOT
[ "${ALL:-0}" = 1 ] && qstep ab-q-fit   3600 env EXTRA_ENV="$T" bash -c 'bench3 "$@"' _ ab-q-fit 256 $Q35 $Q35_ARGS
[ "${ALL:-0}" = 1 ] && qstep ab-q-up05  3600 env EXTRA_ENV="$T" bash -c 'bench3 "$@"' _ ab-q-up05 256 $Q35 $Q35_ARGS -cmoe --moe-cache-mib $QB --moe-cache-cpu-share 0.5
}
echo "AB DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
