#!/bin/bash
# Patch 107's measurement: rocprof kernel statistics of one 2048-token Qwen3.6 35B chunk (llama-perplexity, default
# batch), the run B1 profiled for stream-K (migration/b1/run-streamk.sh, step sk-q35-pp), now with the B2 image:
# time per transposed concat (B1: concat_non_cont).
. "$(dirname "$0")/lib.sh"
. $LLAMA_TREE/container-args.sh; gfx803_gpu_args
export GFX803_ARGS_STR="${GFX803_ARGS[*]}"
P=$OUT/prof107; mkdir -p "$P"; chmod 777 "$P"; export P
prof() {
  # shellcheck disable=SC2086
  docker run --rm --name b2s-prof $GFX803_ARGS_STR -e LD_LIBRARY_PATH=/opt/b1/bin -w /opt/b1/bin \
    -v "$P:/o" -v "$R/ollama:$R/ollama:ro" -v "$R/workspace/baseline-6.4.4/llm/texts:/txt:ro" -e HOME=/o \
    --entrypoint /opt/rocm/bin/rocprof b2-ollama:b12734 --stats -o /o/run.csv \
    /opt/b1/bin/llama-perplexity -m $R/ollama/models/blobs/sha256-ae2fb73ac0da875640269f1e65e9c7fb415b066c6d544c3eef9adb0d03f04792 \
    -f /txt/kld-text.txt -c 2048 --chunks 1 -t 8
  grep -i concat "$P"/run.stats.csv | cut -c1-80
}
export -f prof
step p107-q35-pp 3600 bash -c prof
