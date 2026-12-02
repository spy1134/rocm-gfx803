#!/bin/bash
# B4 card queue 8: the final set (full2 = every B4 patch, 101 as its occupancy table) against the same set without
# 137 (no137b) and without 127 and 137 (no127b), lib 117 (no 100/101/128) and 100only (B2 + 100): Qwen3.6 35B
# -ncmoe 99 and Qwen3.5 4B prompts, one container per model.
M=$(dirname "$(readlink -f "$0")")
. "$M/lib.sh"; . "$M/bench-lib.sh"
O=$R/ollama
Q4B=$O/import/qwen3.5-4b-heretic/Qwen3.5-4B-heretic-Q5_K_M.gguf
LB="./llama-bench -fa 1 -ctk q8_0 -ctv q8_0 -n 0 -r 3 -o md"
"$M/multi.sh" q35b "full2 no137b no127b 117 100only base" \
  "$LB -m $O/$Q35 -ngl 99 -ncmoe 99 -p 2048 -b 2048 -ub 2048 && $LB -m $O/$Q35 -ngl 99 -ncmoe 99 -p 512 -b 512 -ub 512 && $LB -m $O/$Q35 -ngl 99 -ncmoe 99 -p 128,256 -b 256 -ub 256 && $LB -m $O/$Q35 -ngl 99 -ncmoe 99 -p 752 -b 752 -ub 752" || exit $?
"$M/multi.sh" q4bb "full2 no137b no127b 117" \
  "$LB -m $Q4B -ngl 99 -p 512,2048 -b 2048 -ub 512 && $LB -m $Q4B -ngl 99 -p 752,1000 -b 1024 -ub 1024" || exit $?
echo "QUEUE8 DONE"
