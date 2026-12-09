#!/bin/bash
# B4 card queue 5: 101 and 128 with 101's fp32 tile path switched off (libs 101t, 128t: 101's occupancy table and 128
# only), attention op times and Qwen3.5 4B prompts at depth, for comparison with queue 4's opsfa step (117 101 128).
M=$(dirname "$(readlink -f "$0")")
. "$M/lib.sh"
Q4B=$R/ollama/import/qwen3.5-4b-heretic/Qwen3.5-4B-heretic-Q5_K_M.gguf
LB="./llama-bench -fa 1 -ctk q8_0 -ctv q8_0 -n 0 -r 3 -o md"
T="cp /libs/test-backend-ops-b4 ./tbo4 && GGML_TBO_B4"
"$M/multi.sh" opsfa2 "101t 128t 117" "$T=perf ./tbo4 perf -b ROCm0 -o FLASH_ATTN_EXT && $LB -m $Q4B -ngl 99 -p 512 -d 0,4096,8192" || exit $?
echo "QUEUE5 DONE"
