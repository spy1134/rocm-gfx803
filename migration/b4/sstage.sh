#!/bin/bash
# sstage.sh SET LIB...: llama-bench prompt speed per library (b2img = the B2 image's own library, else
# workspace/scratch/rocm10/b4/libs/LIB), one card step per library and model set, waiting for a quiet host first.
# ROUND (default 1) names the round, so a second pass in another order keeps its own logs.
#   q4b   Qwen3.5 4B Q5_K_M, all on the card: pp512 and pp2048 (512-token batches), pp752 and pp1000 (one batch each)
#   q4bd  the same model, pp512 at 0, 4096 and 8192 tokens deep
#   q35   Qwen3.6 35B-A3B, every expert in system RAM (-ncmoe 99): pp2048 in one 2048-token batch, pp512
#   q35s  the same, short prompts: pp128 and pp256 (one batch each)
#   gemma Gemma 4 26B-A4B, every expert in system RAM: pp2048 in 512-token batches
#   q38   Qwen3.8 27B, fit to the card with a 1024 MiB margin: pp512 and pp2048 (512-token batches)
. "$(dirname "$0")/lib.sh"; . "$(dirname "$0")/bench-lib.sh"
set_=$1; shift
Q4B=import/qwen3.5-4b-heretic/Qwen3.5-4B-heretic-Q5_K_M.gguf
COMMON="-fa 1 -ctk q8_0 -ctv q8_0 -n 0 -r 3 -o md"
for lib in "$@"; do
  l=$lib; [ "$lib" = b2img ] && l=
  case $set_ in
    q4b)   A="$Q4B -ngl 99 $COMMON -p 512,2048 -b 2048 -ub 512; lbench '$l' $Q4B -ngl 99 $COMMON -p 752,1000 -b 1024 -ub 1024" ;;
    q4bd)  A="$Q4B -ngl 99 $COMMON -p 512 -d 0,4096,8192" ;;
    q35)   A="$Q35 -ngl 99 -ncmoe 99 $COMMON -p 2048 -b 2048 -ub 2048; lbench '$l' $Q35 -ngl 99 -ncmoe 99 $COMMON -p 512 -b 512 -ub 512" ;;
    q35s)  A="$Q35 -ngl 99 -ncmoe 99 $COMMON -p 128,256 -b 256 -ub 256" ;;
    gemma) A="$GEMMA -ngl 99 -ncmoe 99 $COMMON -p 2048 -b 2048 -ub 512" ;;
    q38)   A="$Q38 -fitt 1024 $COMMON -p 512,2048 -b 2048 -ub 512" ;;
  esac
  waitquiet
  step "lb-$set_-$lib-r${ROUND:-1}" 3000 bash -c "lbench '$l' $A"
done
