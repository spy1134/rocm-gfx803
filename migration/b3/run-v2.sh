#!/bin/bash
# run-v2.sh: the B3 build with the overlap change (moe_overlap: Qwen's shared expert and Gemma 4's dense MLP go into the
# graph right after the cached experts) and the fit sizing the list cache. Speed: the fixed cache at the A/B's budget
# with the overlap (against ab-*-fixed), then the fit's own budget, two server starts. KL divergence against the CPU
# on B2's streams at one-token and full batches with the fit's budget (FITT as the baseline: Gemma 2200, Qwen 1400).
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
step v2-g-fixed-ov  3600 env EXTRA_ENV="$TR" bash -c 'bench3 "$@"' _ v2-g-fixed-ov 256 $GEMMA $GEMMA_ARGS -cmoe --moe-cache-mib $GB $L
step v2-q-fixed-ov  3600 env EXTRA_ENV="$TR" bash -c 'bench3 "$@"' _ v2-q-fixed-ov 256 $Q35 $Q35_ARGS -cmoe --moe-cache-mib $QB $L
step v2-g-auto-1    3600 env EXTRA_ENV="$TR" bash -c 'bench3 "$@"' _ v2-g-auto-1 256 $GEMMA $GEMMA_ARGS $L
step v2-q-auto-1    3600 env EXTRA_ENV="$TR" bash -c 'bench3 "$@"' _ v2-q-auto-1 256 $Q35 $Q35_ARGS $L
step v2-g-auto-2    3600 env EXTRA_ENV="$TR" bash -c 'bench3 "$@"' _ v2-g-auto-2 256 $GEMMA $GEMMA_ARGS $L
step v2-q-auto-2    3600 env EXTRA_ENV="$TR" bash -c 'bench3 "$@"' _ v2-q-auto-2 256 $Q35 $Q35_ARGS $L
step kld-g-ub1-old  3600 env FITT=2200 BASE=gemma-chat REF=$OLDREF $K gemma-chat-gpu-ub1-old-fixed $GEMMA $T/chat-text.txt 6 gpu -b 2048 -ub 1 $L
step kld-g-ub1      3600 env FITT=2200 BASE=gemma-chat $K gemma-chat-gpu-ub1-fixed $GEMMA $T/chat-text.txt 6 gpu -b 2048 -ub 1 $L
step kld-g-def      3600 env FITT=2200 BASE=gemma-chat $K gemma-chat-gpu-fixed $GEMMA $T/chat-text.txt 6 gpu $L
step kld-q-ub1      3600 env BASE=q35-text $K q35-text-gpu-ub1-fixed $Q35 $T/kld-text.txt 2 gpu -b 2048 -ub 1 $L
step kld-q-def      3600 env BASE=q35-text $K q35-text-gpu-fixed $Q35 $T/kld-text.txt 2 gpu $L
}
echo "V2 DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
