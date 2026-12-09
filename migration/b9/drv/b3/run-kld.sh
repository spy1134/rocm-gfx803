#!/bin/bash
# run-kld.sh: KL divergence against the CPU on B2's streams (B1's references, the baseline's plain-text Gemma 4
# reference for the -old step) with the B3 build: the list cache in its fixed mode, sized by the fit (FITT as the
# baseline: Gemma 4 2200, Qwen3.6 35B 1400), at one-token batches (every token takes the fixed lookup) and at
# full batches (the large-batch path, which copies cached experts from the cache).
export IMG=b2-ollama:b12734  # the scratch build's binaries are mounted over the image's /opt/b1/bin
. $LLAMA_B12973_TREE/migration/b9/drv/b3/lib.sh
. $LLAMA_B12973_TREE/migration/b9/drv/b3/bench-lib.sh
export BIN=${BIN:-$B/bin}
K=$H/kld.sh
T=$R/workspace/baseline-6.4.4/llm/texts
OLDREF=$R/workspace/baseline-6.4.4/llm/ref
L="--moe-cache-cpu-share 1 --moe-cache-list $HOT"
# shellcheck disable=SC2086
{
step kld-g-ub1-old  3600 env FITT=2200 BASE=gemma-chat REF=$OLDREF $K gemma-chat-gpu-ub1-old-fixed $GEMMA $T/chat-text.txt 6 gpu -b 2048 -ub 1 $L
step kld-g-ub1      3600 env FITT=2200 BASE=gemma-chat $K gemma-chat-gpu-ub1-fixed $GEMMA $T/chat-text.txt 6 gpu -b 2048 -ub 1 $L
step kld-g-def      3600 env FITT=2200 BASE=gemma-chat $K gemma-chat-gpu-fixed $GEMMA $T/chat-text.txt 6 gpu $L
step kld-q-ub1      3600 env BASE=q35-text $K q35-text-gpu-ub1-fixed $Q35 $T/kld-text.txt 2 gpu -b 2048 -ub 1 $L
step kld-q-def      3600 env BASE=q35-text $K q35-text-gpu-fixed $Q35 $T/kld-text.txt 2 gpu $L
}
echo "KLD DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
