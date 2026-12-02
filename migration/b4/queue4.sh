#!/bin/bash
# B4 card queue 4: the remaining measurements as one container per step (multi.sh), libraries alternating inside
# the step. Libraries: per-patch cumulative 106 127 137 118 148 117 101 128, then 100 = every B4 patch; 100only =
# B2 + 100; no137 = every patch but 137; no127 = every patch but 127 and 137.
M=$(dirname "$(readlink -f "$0")")
. "$M/lib.sh"; . "$M/bench-lib.sh"
O=$R/ollama
Q4B=$O/import/qwen3.5-4b-heretic/Qwen3.5-4B-heretic-Q5_K_M.gguf
LB="./llama-bench -fa 1 -ctk q8_0 -ctv q8_0 -n 0 -r 3 -o md"
T="cp /libs/test-backend-ops-b4 ./tbo4 && GGML_TBO_B4"
run() { "$M/multi.sh" "$@" || exit $?; }
SECS=3000 run test100 "100" "$T=eval ./tbo4 test -b ROCm0 -o MUL_MAT && $T=eval ./tbo4 test -b ROCm0 -o MUL_MAT_ID"
grep -q 'FAILED m-test100\|FAULT m-test100\|NOT RUN m-test100' $B/out/summary.txt && ! [ -e $B/out/m-test100-r1.done ] && { echo "QUEUE4 STOPPED: correctness"; exit 1; }
run q4b "b2img 100only 106 127 137 117 100 no137 no127" \
  "$LB -m $Q4B -ngl 99 -p 512,2048 -b 2048 -ub 512 && $LB -m $Q4B -ngl 99 -p 752,1000 -b 1024 -ub 1024"
run q35 "128 100only 100 no137 no127" \
  "$LB -m $O/$Q35 -ngl 99 -ncmoe 99 -p 2048 -b 2048 -ub 2048 && $LB -m $O/$Q35 -ngl 99 -ncmoe 99 -p 512 -b 512 -ub 512 && $LB -m $O/$Q35 -ngl 99 -ncmoe 99 -p 128,256 -b 256 -ub 256"
run gemma "b2img 106 118 148 128 100" "$LB -m $O/$GEMMA -ngl 99 -ncmoe 99 -p 2048 -b 2048 -ub 512"
run opsmmid "base 118 148" "$T=perf ./tbo4 perf -b ROCm0 -o MUL_MAT_ID"
run opsmm "base 100only 106 127 137" "$T=perf ./tbo4 perf -b ROCm0 -o MUL_MAT"
run opsfa "117 101 128" "$T=perf ./tbo4 perf -b ROCm0 -o FLASH_ATTN_EXT && $LB -m $Q4B -ngl 99 -p 512 -d 0,4096,8192"
SECS=4000 run q38 "b2img 100" "./llama-bench -fa 1 -ctk q8_0 -ctv q8_0 -n 0 -r 2 -o md -m $O/$Q38 -fitt 1024 -p 512,2048 -b 2048 -ub 512"
echo "QUEUE4 DONE"
