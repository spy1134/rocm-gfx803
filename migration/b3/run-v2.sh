#!/bin/bash
# run-v2.sh: the B3 image (b3-ollama:b12734, its own binaries) with the overlap change (moe_overlap: Qwen's shared expert and Gemma 4's dense MLP go into
# the graph right after the cached experts), the event-based hand-off of host-split results (139's port; off with
# GGML_SCHED_HOST_READ_EVENT=0) and no zero slots in the fixed cache.
#   *-ov       fixed list cache at the A/B's budget, six greedy prompts: against ab-*-fixed (overlap + 139)
#   *-ov-e0    the same with GGML_SCHED_HOST_READ_EVENT=0: 139's share
#   *-auto-N   the fit sizing the cache (start-ollama.sh's margin + FITT_EXTRA), the full llmbench set, two server
#              starts: the figures BASELINE.md is compared with
#   kld-*      KL divergence on B2's streams with the image (one-token batches take the fixed lookups)
#   tbo-*      test-backend-ops: every op (B2's gate), and MUL_MAT_ID with skipped ids through the image's
#              libggml-hip (the scratch build's test binary, whose measurement-only switch runs those cases on ROCm0)
. $LLAMA_TREE/migration/b3/lib.sh
. $LLAMA_TREE/migration/b3/bench-lib.sh
export IMG=${B3IMG:-b3-ollama:b12734} BIN=${BIN:-none}  # lib.sh defaults IMG to the B2 image: set it here, not as a default
GB=${GB:-3524} QB=${QB:-4452}
L="--moe-cache-cpu-share 1 --moe-cache-list $HOT"
TR=""
K=$H/kld.sh
OLDREF=$R/workspace/baseline-6.4.4/llm/ref
tbo() {  # LABEL TESTBIN ARGS...
  local l=$1 t=$2; shift 2
  . $LLAMA_TREE/container-args.sh; gfx803_gpu_args
  docker run --rm --name b3s-tbo-$l "${GFX803_ARGS[@]}" -e B3_SKIP_IDS_MMVQ=1 -e LD_LIBRARY_PATH=/opt/b1/bin -w /opt/b1/bin \
    -v "$B/bin/test-backend-ops:/opt/b3t/test-backend-ops:ro" --entrypoint "$t" "$IMG" "$@" > "$OUT/tbo-$l.full.log" 2>&1
  local rc=$?
  grep -E 'tests passed|FAIL' "$OUT/tbo-$l.full.log" | tail -5
  grep -q 'tests passed' "$OUT/tbo-$l.full.log" || return 1
  return $rc
}
export -f tbo
T=$R/workspace/baseline-6.4.4/llm/texts
# shellcheck disable=SC2086
{
step tbo-mmid-skip 1800 bash -c 'tbo mmid-skip /opt/b3t/test-backend-ops -o MUL_MAT_ID -b ROCm0'
step tbo-all        3600 bash -c 'tbo all /opt/b1/bin/test-backend-ops -b ROCm0'
step kld-q-ub1-i  3600 env BASE=q35-text $K q35-text-gpu-ub1-img $Q35 $T/kld-text.txt 2 gpu -b 2048 -ub 1 $L
step kld-q-def-i  3600 env BASE=q35-text $K q35-text-gpu-img $Q35 $T/kld-text.txt 2 gpu $L
step kld-g-ub1-old-i 3600 env FITT=2200 BASE=gemma-chat REF=$OLDREF $K gemma-chat-gpu-ub1-old-img $GEMMA $T/chat-text.txt 6 gpu -b 2048 -ub 1 $L
step kld-g-ub1-i  3600 env FITT=2200 BASE=gemma-chat $K gemma-chat-gpu-ub1-img $GEMMA $T/chat-text.txt 6 gpu -b 2048 -ub 1 $L
step kld-g-def-i  3600 env FITT=2200 BASE=gemma-chat $K gemma-chat-gpu-img $GEMMA $T/chat-text.txt 6 gpu $L
SHORT=1 qstep v2-g-ov     3600 env EXTRA_ENV="$TR" bash -c 'bench3 "$@"' _ v2-g-ov 256 $GEMMA $GEMMA_ARGS -cmoe --moe-cache-mib $GB $L
SHORT=1 qstep v2-g-ov-e0  3600 env EXTRA_ENV="$TR -e GGML_SCHED_HOST_READ_EVENT=0" bash -c 'bench3 "$@"' _ v2-g-ov-e0 256 $GEMMA $GEMMA_ARGS -cmoe --moe-cache-mib $GB $L
SHORT=1 qstep v2-q-ov     3600 env EXTRA_ENV="$TR" bash -c 'bench3 "$@"' _ v2-q-ov 256 $Q35 $Q35_ARGS -cmoe --moe-cache-mib $QB $L
SHORT=1 qstep v2-q-ov-e0  3600 env EXTRA_ENV="$TR -e GGML_SCHED_HOST_READ_EVENT=0" bash -c 'bench3 "$@"' _ v2-q-ov-e0 256 $Q35 $Q35_ARGS -cmoe --moe-cache-mib $QB $L
SHORT=0 FITT_EXTRA=${FITT_EXTRA:-256} qstep v2-g-auto-1 5400 env EXTRA_ENV="$TR" bash -c 'bench3 "$@"' _ v2-g-auto-1 256 $GEMMA $GEMMA_ARGS $L
SHORT=0 FITT_EXTRA=${FITT_EXTRA:-256} qstep v2-q-auto-1 5400 env EXTRA_ENV="$TR" bash -c 'bench3 "$@"' _ v2-q-auto-1 256 $Q35 $Q35_ARGS $L
SHORT=0 FITT_EXTRA=${FITT_EXTRA:-256} qstep v2-g-auto-2 5400 env EXTRA_ENV="$TR" bash -c 'bench3 "$@"' _ v2-g-auto-2 256 $GEMMA $GEMMA_ARGS $L
SHORT=0 FITT_EXTRA=${FITT_EXTRA:-256} qstep v2-q-auto-2 5400 env EXTRA_ENV="$TR" bash -c 'bench3 "$@"' _ v2-q-auto-2 256 $Q35 $Q35_ARGS $L
}
echo "V2 DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
