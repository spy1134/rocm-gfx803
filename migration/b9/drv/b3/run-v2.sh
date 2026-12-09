#!/bin/bash
# run-v2.sh: the B3 image (b3-ollama:b12734, its own binaries) with the overlap change (moe_overlap: Qwen's shared expert and Gemma 4's dense MLP go into
# the graph right after the cached experts), the event-based hand-off of host-split results (139's port; off with
# GGML_SCHED_HOST_READ_EVENT=0) and no zero slots in the fixed cache.
#   *-ov       fixed list cache at the A/B's budget, six greedy prompts: against ab-*-fixed (overlap + 139)
#   *-ov-e0    the same with GGML_SCHED_HOST_READ_EVENT=0: 139's share
#   *-auto-N   the fit sizing the cache (start-ollama.sh's margin + FITT_EXTRA), the full llmbench set, two server
#              starts: the figures BASELINE.md is compared with
#   kld-*      KL divergence on B2's streams with the image (one-token batches take the fixed lookups)
#   tbo-all-N  test-backend-ops with the image's own binary: every op (B2's gate), in four op groups so that other
#              jobs get the card between them (the groups add up to B2's 21004 cases)
# run-v2.sh check: the tbo and kld steps (no speed figures; they may run beside a desktop session, which the KL
#                  divergence runs then add to their fit target: their cache is smaller than in the headless runs)
# run-v2.sh speed: the v2-* steps (qstep: load at most 4, no desktop session)
# MUL_MAT_ID with skipped ids on the image's libraries is s141r.sh image-full (GPU_RISKY=1, headless only).
export IMG=b3-ollama:b12734 BIN=none  # the image's own binaries
. $LLAMA_B12973_TREE/migration/b9/drv/b3/lib.sh
. $LLAMA_B12973_TREE/migration/b9/drv/b3/bench-lib.sh
MODE=${1:?usage: run-v2.sh check|speed}
GB=${GB:-3524} QB=${QB:-4452}
L="--moe-cache-cpu-share 1 --moe-cache-list $HOT"
TR=""
K=$H/kld.sh
OLDREF=$R/workspace/baseline-6.4.4/llm/ref
tbo() {  # LABEL TESTBIN ARGS...
  local l=$1 t=$2; shift 2
  . $LLAMA_B12973_TREE/container-args.sh; gfx803_gpu_args
  echo "image $IMG $(imgid "$IMG"), test binary $t"
  docker run --rm --name b9-tbo-$l "${GFX803_ARGS[@]}" -e LD_LIBRARY_PATH=/opt/b1/bin -w /opt/b1/bin \
    --entrypoint "$t" "$IMG" "$@" > "$OUT/tbo-$l.full.log" 2>&1
  local rc=$?
  grep -E 'tests passed|FAIL' "$OUT/tbo-$l.full.log" | tail -5
  grep -q 'tests passed' "$OUT/tbo-$l.full.log" || return 1
  return $rc
}
export -f tbo
T=$R/workspace/baseline-6.4.4/llm/texts
# shellcheck disable=SC2086
{
if [ "$MODE" = check ]; then
for g in 1:'^[A-E]' 2:'^F' 3:'^[G-M]' 4:'^[N-Z]'; do
  GPU_HEAVY=0 step tbo-all-${g%%:*} 7200 bash -c 'tbo "$1" /opt/b1/bin/test-backend-ops -b ROCm0 -o "$2"' _ all-${g%%:*} "${g#*:}"
done
export FIT_PLUS_DESKTOP=1
step kld-q-ub1-i  3600 env BASE=q35-text $K q35-text-gpu-ub1-img $Q35 $T/kld-text.txt 2 gpu -b 2048 -ub 1 $L
step kld-q-def-i  3600 env BASE=q35-text $K q35-text-gpu-img $Q35 $T/kld-text.txt 2 gpu $L
step kld-g-ub1-old-i 3600 env FITT=2200 BASE=gemma-chat REF=$OLDREF $K gemma-chat-gpu-ub1-old-img $GEMMA $T/chat-text.txt 6 gpu -b 2048 -ub 1 $L
step kld-g-ub1-i  3600 env FITT=2200 BASE=gemma-chat $K gemma-chat-gpu-ub1-img $GEMMA $T/chat-text.txt 6 gpu -b 2048 -ub 1 $L
step kld-g-def-i  3600 env FITT=2200 BASE=gemma-chat $K gemma-chat-gpu-img $GEMMA $T/chat-text.txt 6 gpu $L
echo "V2 CHECK DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
exit 0
fi
SHORT=1 qstep v2-g-ov     3600 env EXTRA_ENV="$TR" bash -c 'bench3 "$@"' _ v2-g-ov 256 $GEMMA $GEMMA_ARGS -cmoe --moe-cache-mib $GB $L
SHORT=1 qstep v2-g-ov-e0  3600 env EXTRA_ENV="$TR -e GGML_SCHED_HOST_READ_EVENT=0" bash -c 'bench3 "$@"' _ v2-g-ov-e0 256 $GEMMA $GEMMA_ARGS -cmoe --moe-cache-mib $GB $L
SHORT=1 qstep v2-q-ov     3600 env EXTRA_ENV="$TR" bash -c 'bench3 "$@"' _ v2-q-ov 256 $Q35 $Q35_ARGS -cmoe --moe-cache-mib $QB $L
SHORT=1 qstep v2-q-ov-e0  3600 env EXTRA_ENV="$TR -e GGML_SCHED_HOST_READ_EVENT=0" bash -c 'bench3 "$@"' _ v2-q-ov-e0 256 $Q35 $Q35_ARGS -cmoe --moe-cache-mib $QB $L
SHORT=0 FITT_EXTRA=${FITT_EXTRA:-256} qstep v2-g-auto-1 5400 env EXTRA_ENV="$TR" bash -c 'bench3 "$@"' _ v2-g-auto-1 256 $GEMMA $GEMMA_ARGS $L
SHORT=0 FITT_EXTRA=${FITT_EXTRA:-256} qstep v2-q-auto-1 5400 env EXTRA_ENV="$TR" bash -c 'bench3 "$@"' _ v2-q-auto-1 256 $Q35 $Q35_ARGS $L
SHORT=0 FITT_EXTRA=${FITT_EXTRA:-256} qstep v2-g-auto-2 5400 env EXTRA_ENV="$TR" bash -c 'bench3 "$@"' _ v2-g-auto-2 256 $GEMMA $GEMMA_ARGS $L
SHORT=0 FITT_EXTRA=${FITT_EXTRA:-256} qstep v2-q-auto-2 5400 env EXTRA_ENV="$TR" bash -c 'bench3 "$@"' _ v2-q-auto-2 256 $Q35 $Q35_ARGS $L
}
echo "V2 SPEED DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
