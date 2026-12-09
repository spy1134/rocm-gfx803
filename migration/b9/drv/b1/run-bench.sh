#!/bin/bash
# run-bench.sh [gemma|q35|q38|all]: greedy text and speed (llmbench.py) through the B1 image's llama-server, with the
# arguments Ollama 0.40.19 passes for the baseline's tags (llm/llama_server.go: -c num_ctx, -np 1, --load-mode none
# for use_mmap false, q8_0 cache, --flash-attn auto, -b/-ub num_batch) and the fit target start-ollama.sh computes
# (VRAM in use by non-ROCm clients + 512 MiB). Qwen3.8 27B with the baseline's srv.sh arguments, plain and MTP n1.
. $LLAMA_B12973_TREE/migration/b9/drv/b1/lib.sh
. $LLAMA_B12973_TREE/migration/b9/drv/b1/bench-lib.sh
only=${1:-all}
# shellcheck disable=SC2086
if [ "$only" = all ] || [ "$only" = gemma ]; then
step bench-gemma-1 3600 bash -c 'bench "$@"' _ gemma-1 256 ollama $GEMMA $GEMMA_ARGS
step bench-gemma-2 3600 bash -c 'bench "$@"' _ gemma-2 256 ollama $GEMMA $GEMMA_ARGS
fi
if [ "$only" = all ] || [ "$only" = q35 ]; then
step bench-q35-1 3600 bash -c 'bench "$@"' _ q35-1 256 ollama $Q35 $Q35_ARGS
step bench-q35-2 3600 bash -c 'bench "$@"' _ q35-2 256 ollama $Q35 $Q35_ARGS
fi
if [ "$only" = all ] || [ "$only" = q38 ]; then
step bench-q38-plain 7200 bash -c 'bench "$@"' _ q38-plain 200 none $Q38 $Q38_ARGS
step bench-q38-mtp1 7200 bash -c 'bench "$@"' _ q38-mtp1 200 none $Q38 $Q38_ARGS -md $MTP --spec-type draft-mtp --spec-draft-n-max 1
fi
echo "BENCH $only DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
