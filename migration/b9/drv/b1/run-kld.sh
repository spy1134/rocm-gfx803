#!/bin/bash
# run-kld.sh: KL divergence of the three baseline models with the unpatched b12734 build, same texts, chunks and
# fit targets as the baseline. Each model: fresh CPU reference (base), then the GPU at the default batch and at a
# one-token (Qwen3.8 27B: two-token) batch, each against the new CPU reference and against the baseline's.
. $LLAMA_B12973_TREE/migration/b9/drv/b1/lib.sh
K=$H/kld.sh
T=$R/workspace/baseline-6.4.4/llm/texts
OLDREF=$R/workspace/baseline-6.4.4/llm/ref
GEMMA=models/blobs/sha256-69d2613cfed771fb678b6abb6e4cb818cd374e805a9bc90b70a9619b8845c527
Q35=models/blobs/sha256-ae2fb73ac0da875640269f1e65e9c7fb415b066c6d544c3eef9adb0d03f04792
Q38=import/qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_M.gguf
only=${1:-all}
if [ "$only" = all ] || [ "$only" = q35 ]; then
step kld-q35-base 3600 $K q35-text $Q35 $T/kld-text.txt 2 base
step kld-q35-gpu 3600 $K q35-text-gpu $Q35 $T/kld-text.txt 2 gpu
step kld-q35-gpu-old 3600 env REF=$OLDREF $K q35-text-gpu-old $Q35 $T/kld-text.txt 2 gpu
step kld-q35-gpu-ub1 3600 $K q35-text-gpu-ub1 $Q35 $T/kld-text.txt 2 gpu -b 2048 -ub 1
step kld-q35-gpu-ub1-old 3600 env REF=$OLDREF $K q35-text-gpu-ub1-old $Q35 $T/kld-text.txt 2 gpu -b 2048 -ub 1
fi
if [ "$only" = all ] || [ "$only" = gemma ]; then
step kld-gemma-base 3600 $K gemma-chat $GEMMA $T/chat-text.txt 6 base
step kld-gemma-gpu 3600 env FITT=2200 $K gemma-chat-gpu $GEMMA $T/chat-text.txt 6 gpu
step kld-gemma-gpu-old 3600 env FITT=2200 REF=$OLDREF $K gemma-chat-gpu-old $GEMMA $T/chat-text.txt 6 gpu
step kld-gemma-gpu-ub1 3600 env FITT=2200 $K gemma-chat-gpu-ub1 $GEMMA $T/chat-text.txt 6 gpu -b 2048 -ub 1
step kld-gemma-gpu-ub1-old 3600 env FITT=2200 REF=$OLDREF $K gemma-chat-gpu-ub1-old $GEMMA $T/chat-text.txt 6 gpu -b 2048 -ub 1
fi
if [ "$only" = all ] || [ "$only" = q38 ]; then
step kld-q38-base 3600 $K q38-text $Q38 $T/kld-text.txt 2 base
step kld-q38-gpu 3600 $K q38-text-gpu $Q38 $T/kld-text.txt 2 gpu
step kld-q38-gpu-old 3600 env REF=$OLDREF $K q38-text-gpu-old $Q38 $T/kld-text.txt 2 gpu
step kld-q38-gpu-ub2 3600 $K q38-text-gpu-ub2 $Q38 $T/kld-text.txt 2 gpu -ub 2
step kld-q38-gpu-ub2-old 3600 env REF=$OLDREF $K q38-text-gpu-ub2-old $Q38 $T/kld-text.txt 2 gpu -ub 2
fi
echo "KLD $only DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
