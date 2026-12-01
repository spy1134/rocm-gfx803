#!/bin/bash
# run-v2.sh: the B3 image (b3-ollama:b12734, its own binaries) with the overlap change (moe_overlap: Qwen's shared expert and Gemma 4's dense MLP go into
# the graph right after the cached experts), the event-based hand-off of host-split results (139's port; off with
# GGML_SCHED_HOST_READ_EVENT=0) and no zero slots in the fixed cache.
#   *-ov       fixed list cache at the A/B's budget, six greedy prompts: against ab-*-fixed (overlap + 139)
#   *-ov-e0    the same with GGML_SCHED_HOST_READ_EVENT=0: 139's share
#   *-auto-N   the fit sizing the cache (start-ollama.sh's margin + FITT_EXTRA), the full llmbench set, two server
#              starts: the figures BASELINE.md is compared with
#   kld-q-ub1-e  Qwen3.6 35B at one-token batches: must equal run-kld.sh's figure digit for digit (ordering only)
. $LLAMA_TREE/migration/b3/lib.sh
. $LLAMA_TREE/migration/b3/bench-lib.sh
export IMG=${IMG:-b3-ollama:b12734} BIN=${BIN:-none}
GB=${GB:-3524} QB=${QB:-4452}
L="--moe-cache-cpu-share 1 --moe-cache-list $HOT"
TR="-e B3_POOL_TRACE=1"
K=$H/kld.sh
T=$R/workspace/baseline-6.4.4/llm/texts
# shellcheck disable=SC2086
{
SHORT=1 qstep v2-g-ov     3600 env EXTRA_ENV="$TR" bash -c 'bench3 "$@"' _ v2-g-ov 256 $GEMMA $GEMMA_ARGS -cmoe --moe-cache-mib $GB $L
SHORT=1 qstep v2-g-ov-e0  3600 env EXTRA_ENV="$TR -e GGML_SCHED_HOST_READ_EVENT=0" bash -c 'bench3 "$@"' _ v2-g-ov-e0 256 $GEMMA $GEMMA_ARGS -cmoe --moe-cache-mib $GB $L
SHORT=1 qstep v2-q-ov     3600 env EXTRA_ENV="$TR" bash -c 'bench3 "$@"' _ v2-q-ov 256 $Q35 $Q35_ARGS -cmoe --moe-cache-mib $QB $L
SHORT=1 qstep v2-q-ov-e0  3600 env EXTRA_ENV="$TR -e GGML_SCHED_HOST_READ_EVENT=0" bash -c 'bench3 "$@"' _ v2-q-ov-e0 256 $Q35 $Q35_ARGS -cmoe --moe-cache-mib $QB $L
step kld-q-ub1-e 3600 env BASE=q35-text $K q35-text-gpu-ub1-fixed-e $Q35 $T/kld-text.txt 2 gpu -b 2048 -ub 1 $L
SHORT=0 FITT_EXTRA=${FITT_EXTRA:-256} qstep v2-g-auto-1 5400 env EXTRA_ENV="$TR" bash -c 'bench3 "$@"' _ v2-g-auto-1 256 $GEMMA $GEMMA_ARGS $L
SHORT=0 FITT_EXTRA=${FITT_EXTRA:-256} qstep v2-q-auto-1 5400 env EXTRA_ENV="$TR" bash -c 'bench3 "$@"' _ v2-q-auto-1 256 $Q35 $Q35_ARGS $L
SHORT=0 FITT_EXTRA=${FITT_EXTRA:-256} qstep v2-g-auto-2 5400 env EXTRA_ENV="$TR" bash -c 'bench3 "$@"' _ v2-g-auto-2 256 $GEMMA $GEMMA_ARGS $L
SHORT=0 FITT_EXTRA=${FITT_EXTRA:-256} qstep v2-q-auto-2 5400 env EXTRA_ENV="$TR" bash -c 'bench3 "$@"' _ v2-q-auto-2 256 $Q35 $Q35_ARGS $L
}
echo "V2 DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
