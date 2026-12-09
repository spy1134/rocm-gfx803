#!/bin/bash
# diag.sh LABEL MODEL(gemma|q35): llama-completion with the diagnostic dev library (GGML_CUDA_DEBUG: every fused node
# group is logged) for a 20-token prompt and 4 generated tokens, list cache as in the speed set. The log shows which
# fusions run in a one-token graph. Output OUT/diag-LABEL.log.
. $LLAMA_TREE/migration/b6/lib.sh
l=$1 m=$2
case $m in
  gemma) M=$GEMMA; A="-c 4096 -np 1 -ctk q8_0 -ctv q8_0 -fa auto -b 1024 -ub 1024 -cmoe --moe-cache-mib 3500 $L" ;;
  q35)   M=$Q35;   A="-c 4096 -np 1 -ctk q8_0 -ctv q8_0 -fa auto -b 2048 -ub 2048 -cmoe --moe-cache-mib 4400 $L" ;;
esac
. $LLAMA_TREE/container-args.sh; gfx803_gpu_args
# shellcheck disable=SC2086
docker run --rm --name b3s-diag "${GFX803_ARGS[@]}" -e LD_LIBRARY_PATH=/opt/b1/bin -e LLAMA_ARG_FIT_TARGET=1400 \
  -v "$B6/libs/diag115/libggml-hip.so:/opt/b1/bin/libggml-hip.so:ro" -v "$R/ollama:$R/ollama:ro" -v "$R/ollama/moe-hot:/moe-hot:ro" \
  -w /opt/b1/bin --entrypoint /opt/b1/bin/llama-completion "$IMG" -m "$R/ollama/$M" $A -t 8 -no-cnv --temp 0 --top-k 1 \
  -n 4 -lv 4 -p "Write the opening of a short story about a lighthouse keeper." > "$OUT/diag-$l.log" 2>&1
rc=$?
grep -c "nodes_fused" "$OUT/diag-$l.log"
exit $rc
