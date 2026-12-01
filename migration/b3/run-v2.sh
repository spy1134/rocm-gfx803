#!/bin/bash
# run-v2.sh: the B3 build with the overlap change (moe_overlap: Qwen's shared expert and Gemma 4's dense MLP go into the
# graph right after the cached experts) and the fit sizing the list cache. Speed: the fixed cache at the A/B's budget
# with the overlap (against ab-*-fixed), then the fit's own budget, two server starts. KL divergence: run-kld.sh.
. $LLAMA_TREE/migration/b3/lib.sh
. $LLAMA_TREE/migration/b3/bench-lib.sh
export BIN=${BIN:-$B/bin}
K=$H/kld.sh
T=$R/workspace/baseline-6.4.4/llm/texts
OLDREF=$R/workspace/baseline-6.4.4/llm/ref
GB=${GB:-3524} QB=${QB:-4452}
L="--moe-cache-cpu-share 1 --moe-cache-list $HOT"
TR="-e B3_POOL_TRACE=1"
# shellcheck disable=SC2086
{
qstep v2-g-fixed-ov  3600 env EXTRA_ENV="$TR" bash -c 'bench3 "$@"' _ v2-g-fixed-ov 256 $GEMMA $GEMMA_ARGS -cmoe --moe-cache-mib $GB $L
qstep v2-q-fixed-ov  3600 env EXTRA_ENV="$TR" bash -c 'bench3 "$@"' _ v2-q-fixed-ov 256 $Q35 $Q35_ARGS -cmoe --moe-cache-mib $QB $L
qstep v2-g-auto-1    3600 env EXTRA_ENV="$TR" bash -c 'bench3 "$@"' _ v2-g-auto-1 256 $GEMMA $GEMMA_ARGS $L
qstep v2-q-auto-1    3600 env EXTRA_ENV="$TR" bash -c 'bench3 "$@"' _ v2-q-auto-1 256 $Q35 $Q35_ARGS $L
qstep v2-g-auto-2    3600 env EXTRA_ENV="$TR" bash -c 'bench3 "$@"' _ v2-g-auto-2 256 $GEMMA $GEMMA_ARGS $L
qstep v2-q-auto-2    3600 env EXTRA_ENV="$TR" bash -c 'bench3 "$@"' _ v2-q-auto-2 256 $Q35 $Q35_ARGS $L
}
echo "V2 DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
