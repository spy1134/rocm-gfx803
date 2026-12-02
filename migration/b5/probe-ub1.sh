#!/bin/bash
# probe-ub1.sh: which attention kernels run in llama-perplexity with one-token batches (Qwen3.6 35B, one 2048-token
# chunk, -ub 1), under rocprof's kernel statistics, in the B5 image.
export IMG=${IMG:-b5-ollama:b12734}
. $LLAMA_B5_TREE/migration/b5/lib.sh
P=$OUT/prof/ub1; mkdir -p "$P"; chmod 777 "$P"; export P
Q35=models/blobs/sha256-ae2fb73ac0da875640269f1e65e9c7fb415b066c6d544c3eef9adb0d03f04792
export Q35
probe() {
  # shellcheck disable=SC2086
  docker run --rm --name "b5prof$$" $GFX803_ARGS_STR -e LD_LIBRARY_PATH=/opt/b1/bin -e LLAMA_ARG_FIT_TARGET=1400 \
    -v "$R/ollama:$R/ollama:ro" -v "$R/workspace/baseline-6.4.4/llm/texts:/txt:ro" -v "$P:/o" -e HOME=/o -w /opt/b1/bin \
    --entrypoint /opt/rocm/bin/rocprof "$IMG" --stats -o /o/run.csv /opt/b1/bin/llama-perplexity \
    -m "$R/ollama/$Q35" -f /txt/kld-text.txt -c 2048 --chunks 1 -t 8 -b 2048 -ub 1 -lv 4
  echo "== attention kernels:"; grep -E 'flash_attn|fattn' "$P"/run.stats.csv | cut -d, -f1-3 | cut -c1-140
}
export -f probe
step probe-ub1 3600 bash -c 'probe'
