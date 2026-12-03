#!/bin/bash
# B6 queue: llama-server profiles of the 6.4.4 baseline image with its HIP backend found (GGML_BACKEND_PATH, as
# Ollama sets it; without it llama-server finds only the CPU backends in /usr/lib/ollama).
. $LLAMA_TREE/migration/b6/lib.sh
E="-e LLAMA_ARG_MOE_HOT=/moe-hot -e GGML_BACKEND_PATH=/usr/lib/ollama/rocm_v7_2/libggml-hip.so"
step ps-g-base2 2400 env DENV="$E" "$D6/profsrv.sh" g-base2 rocm-gfx803-ollama:latest /usr/lib/ollama/llama-server gemma
step ps-q-base2 2400 env DENV="$E" "$D6/profsrv.sh" q-base2 rocm-gfx803-ollama:latest /usr/lib/ollama/llama-server q35
echo "PROF3 DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
