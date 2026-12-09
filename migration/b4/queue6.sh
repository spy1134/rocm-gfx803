#!/bin/bash
# B4 card queue 6: 101 re-ported as its occupancy table only (101r), 128 on it (128r), every patch on that base
# (full2): attention correctness, attention op times, Qwen3.5 4B prompts against lib 117 (no 100/101/128).
M=$(dirname "$(readlink -f "$0")")
. "$M/lib.sh"
Q4B=$R/ollama/import/qwen3.5-4b-heretic/Qwen3.5-4B-heretic-Q5_K_M.gguf
LB="./llama-bench -fa 1 -ctk q8_0 -ctv q8_0 -n 0 -r 3 -o md"
T="cp /libs/test-backend-ops-b4 ./tbo4 && GGML_TBO_B4"
"$M/multi.sh" fatest2 "128r" "$T=eval ./tbo4 test -b ROCm0 -o FLASH_ATTN_EXT" || exit $?
grep -q 'FAILED m-fatest2' $B/out/summary.txt && { echo "QUEUE6 STOPPED: correctness"; exit 1; }
"$M/multi.sh" fa3 "128r full2 117" "$T=perf ./tbo4 perf -b ROCm0 -o FLASH_ATTN_EXT && $LB -m $Q4B -ngl 99 -p 512,2048 -b 2048 -ub 512" || exit $?
echo "QUEUE6 DONE"
