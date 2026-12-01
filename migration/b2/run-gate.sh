#!/bin/bash
# run-gate.sh [tbo|kld|all]: B2 gate checks with the B2 image (IMG, default b2-ollama:b12734): full test-backend-ops
# (ROCm0 against the CPU), then KL divergence of the three baseline models against B1's CPU references with B1's
# texts, chunks and fit targets. Labels get the suffix SFX (default -b2) so B1-image reruns can sit beside them.
export IMG=${IMG:-b2-ollama:b12734}
. "$(dirname "$0")/lib.sh"
SFX=${SFX:-b2}
K=$H/kld.sh
T=$R/workspace/baseline-6.4.4/llm/texts
OLDREF=$R/workspace/baseline-6.4.4/llm/ref
GEMMA=models/blobs/sha256-69d2613cfed771fb678b6abb6e4cb818cd374e805a9bc90b70a9619b8845c527
Q35=models/blobs/sha256-ae2fb73ac0da875640269f1e65e9c7fb415b066c6d544c3eef9adb0d03f04792
Q38=import/qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_M.gguf
only=${1:-all}
. $LLAMA_TREE/container-args.sh; gfx803_gpu_args
export GFX803_ARGS_STR="${GFX803_ARGS[*]}"
if [ "$only" = all ] || [ "$only" = tbo ]; then
  # shellcheck disable=SC2016
  step tbo-$SFX 10800 bash -c 'docker run --rm --name b2s-tbo $GFX803_ARGS_STR -e LD_LIBRARY_PATH=/opt/b1/bin -w /opt/b1/bin --entrypoint /opt/b1/bin/test-backend-ops "$IMG" test -b ROCm0'
  grep -a 'FAIL' "$OUT/tbo-$SFX.log" | grep -av 'Failing tests\|^\s*$' > "$OUT/tbo-$SFX-fail.txt"
  grep -a 'tests passed' "$OUT/tbo-$SFX.log" | tail -1
fi
if [ "$only" = all ] || [ "$only" = kld ]; then
  step kld-gemma-$SFX 3600 env FITT=2200 BASE=gemma-chat $K gemma-chat-gpu-$SFX $GEMMA $T/chat-text.txt 6 gpu
  step kld-gemma-ub1-$SFX 3600 env FITT=2200 BASE=gemma-chat $K gemma-chat-gpu-ub1-$SFX $GEMMA $T/chat-text.txt 6 gpu -b 2048 -ub 1
  step kld-gemma-old-$SFX 3600 env FITT=2200 BASE=gemma-chat REF=$OLDREF $K gemma-chat-gpu-old-$SFX $GEMMA $T/chat-text.txt 6 gpu
  step kld-gemma-ub1-old-$SFX 3600 env FITT=2200 BASE=gemma-chat REF=$OLDREF $K gemma-chat-gpu-ub1-old-$SFX $GEMMA $T/chat-text.txt 6 gpu -b 2048 -ub 1
  step kld-q35-$SFX 3600 env BASE=q35-text $K q35-text-gpu-$SFX $Q35 $T/kld-text.txt 2 gpu
  step kld-q35-ub1-$SFX 3600 env BASE=q35-text $K q35-text-gpu-ub1-$SFX $Q35 $T/kld-text.txt 2 gpu -b 2048 -ub 1
  step kld-q38-$SFX 3600 env BASE=q38-text $K q38-text-gpu-$SFX $Q38 $T/kld-text.txt 2 gpu
  step kld-q38-ub2-$SFX 3600 env BASE=q38-text $K q38-text-gpu-ub2-$SFX $Q38 $T/kld-text.txt 2 gpu -ub 2
fi
echo "GATE $only $SFX DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
