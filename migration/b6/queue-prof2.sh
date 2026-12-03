#!/bin/bash
# B6 queue: llama-server profiles of the 6.4.4 baseline image (b11232 + patches up to 150, hot list via LLAMA_ARG_MOE_HOT)
# and of the merged image (list cache), Gemma 4 and Qwen3.6 35B, for a per-kernel comparison of a generated token.
. $LLAMA_TREE/migration/b6/lib.sh
step ps-g-base 2400 env DENV="-e LLAMA_ARG_MOE_HOT=/moe-hot" "$D6/profsrv.sh" g-base rocm-gfx803-ollama:latest /usr/lib/ollama/llama-server gemma
step ps-q-base 2400 env DENV="-e LLAMA_ARG_MOE_HOT=/moe-hot" "$D6/profsrv.sh" q-base rocm-gfx803-ollama:latest /usr/lib/ollama/llama-server q35
step ps-g-m1 2400 env EXTRA_FIT=256 "$D6/profsrv.sh" g-m1s m1-ollama:b12734 /opt/b1/bin/llama-server gemma $L
step ps-q-m1 2400 env EXTRA_FIT=256 "$D6/profsrv.sh" q-m1s m1-ollama:b12734 /opt/b1/bin/llama-server q35 $L
echo "PROF2 DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
