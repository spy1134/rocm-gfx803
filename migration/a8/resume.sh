#!/bin/bash
# resume.sh: every card step A8 owes, in order, as one detached queue. Each step goes through
# workspace/gpu-step.sh (b3/lib.sh's step / qstep: lock, hold, kernel-log check); a step with a .done marker in
# $A8/out is skipped, so a rerun continues where the last one stopped. A hold (75) or a GPU message (76) stops the
# queue; a 76 step is never repeated.
#   setsid nohup $LLAMA_TREE/migration/a8/resume.sh > $A8/resume.out 2>&1 &
# Inputs (card-free, built before): image a8-ollama:b12734-r3 (Dockerfile.a8), its compiler-flag variants of
# libggml-hip.so in $A8/libs/{a,b,c} with their bin directories $A8/bin-{a,b,c} (prepare-bins.sh):
#   a  default flags
#   b  -mllvm -amdgpu-sched-spill-area-revert=1                        (LLVM 0008's scheduler rule on)
#   c  b + -Xarch_device -fno-slp-vectorize                            (no SLP vectorizer in device code)
# The image's own library is one of them ($A8/image-variant.txt; its own steps cover it, so the variant loops skip it
# except in the op timings). Steps 1-3 are correctness and may run beside a
# desktop session; step 4 is headless only (GPU_RISKY); steps 5-7 are speed (qstep: headless, load <= 4).
. $LLAMA_TREE/migration/a8/lib.sh
set -o pipefail
export TAG=a8
VARIANTS=${VARIANTS:-"a b c"}
run() { "$@" || { rc=$?; [ $rc = 75 ] || [ $rc = 76 ] && { echo "RESUME STOPPED rc=$rc at: $*" | tee -a "$SUM"; exit $rc; }; }; }
for v in $VARIANTS; do [ -f "$(vbin "$v")/libggml-hip.so" ] || { echo "missing $(vbin "$v"): run prepare-bins.sh" >&2; exit 1; }; done
echo "$(date -Is) resume.sh: image $IMG $(imgid "$IMG"), variants $VARIANTS" >> "$SUM"

# 0. The 10.2 runtime under the A8 image: rocminfo lists gfx803 as a KERNEL_DISPATCH agent and llama.cpp sees ROCm0.
GPU_HEAVY=0 step probe 600 bash -c '. $LLAMA_TREE/container-args.sh; gfx803_gpu_args
  docker run --rm --name b3s-probe "${GFX803_ARGS[@]}" -e LD_LIBRARY_PATH=/opt/b1/bin --entrypoint bash "$IMG" -c "
    rocminfo | grep -E \"^  Name: +gfx803|KERNEL_DISPATCH\" | head -4
    rocminfo | grep -q KERNEL_DISPATCH || exit 1
    /opt/b1/bin/llama-server --list-devices 2>&1 | tail -3
    /opt/b1/bin/llama-server --list-devices 2>&1 | grep -q ROCm0"'

# 1. test-backend-ops, every op, ROCm0 against the CPU: the image's own library in M1's four op groups (the same step
#    names as m1/gate.sh check, which then skips them), then each variant library. Pass lists are compared against B6's
#    run of the same groups (b6 out/tbo-all-*.full.log) afterwards.
for g in 1:'^[A-E]' 2:'^F' 3:'^[G-M]' 4:'^[N-Z]'; do
  GPU_HEAVY=0 step tbo-all-${g%%:*} 7200 bash -c 'tbo "$1" -- -b ROCm0 -o "$2"' _ all-${g%%:*} "${g#*:}"
done
IV=$(cat "$A8/image-variant.txt")
for v in $VARIANTS; do [ "$v" = "$IV" ] && continue; for g in 1:'^[A-E]' 2:'^F' 3:'^[G-M]' 4:'^[N-Z]'; do
  GPU_HEAVY=0 step vtbo-$v-${g%%:*} 7200 bash -c 'vtbo "$1" "$2" -- -b ROCm0 -o "$3"' _ v$v-${g%%:*} "$v" "${g#*:}"
done; done
# the gfx803 attention cases (GGML_TBO_GCN4=eval) on every variant: they reach the 102/129-131/144/145 kernels with
# the shapes of the three models
for v in $VARIANTS; do
  GPU_HEAVY=0 step vtbo-$v-gcn4 7200 bash -c 'vtbo "$1" "$2" -e GGML_TBO_GCN4=eval -- -b ROCm0 -o FLASH_ATTN_EXT' _ v$v-gcn4 "$v"
done

# 2. KL divergence against the CPU references (B1's, and the baseline's for Gemma's old stream): M1's check set on the
#    image (the tbo steps above are already done). FIT_PLUS_DESKTOP lets it run beside a desktop session.
run env TAG=a8 "$D8/../m1/gate.sh" check

# 3. KL divergence of the two variants the image does not carry: Gemma 4 (head 256/512 attention, the 0008 kernels) and
#    Qwen3.6 35B, one-token batches (the decode kernels) and the default batch (the prompt kernels).
export FIT_PLUS_DESKTOP=1
for v in $VARIANTS; do
  [ "$v" = "$IV" ] && continue
  step kld-$v-g-ub1 5400 env BIN="$(vbin $v)" FITT=2200 BASE=gemma-chat $K gemma-chat-gpu-ub1-a8$v $GEMMA $T/chat-text.txt 6 gpu -b 2048 -ub 1 $L
  step kld-$v-g-def 3600 env BIN="$(vbin $v)" FITT=2200 BASE=gemma-chat $K gemma-chat-gpu-a8$v $GEMMA $T/chat-text.txt 6 gpu $L
  step kld-$v-q-ub1 3600 env BIN="$(vbin $v)" BASE=q35-text $K q35-text-gpu-ub1-a8$v $Q35 $T/kld-text.txt 2 gpu -b 2048 -ub 1 $L
  step kld-$v-q-def 3600 env BIN="$(vbin $v)" BASE=q35-text $K q35-text-gpu-a8$v $Q35 $T/kld-text.txt 2 gpu $L
done

# 4. Risky sets, headless only (M1's: expert ids of -1 on the matrix-vector kernels, attention with fully masked rows).
run env TAG=a8 "$D8/../m1/gate.sh" risky

# 5. Op speed per variant (headless, load <= 4): the matrix kernels of the three models' weight types (mmvq at 1-8
#    columns, mmq and the 106/118/148 GEMM paths at prompt sizes), MoE expert products, and attention at head sizes
#    64-512 including the gfx803 kernels. One container per call; the image's library is the same as its variant.
for v in $VARIANTS; do
  qstep p-mm-$v 3600 bash -c 'vtbo "$1" "$2" -- perf -b ROCm0 -o MUL_MAT -p "type_a=(q4_K|q5_K|q6_K|q8_0|q5_0|iq4_xs)"' _ p-mm-$v "$v"
  qstep p-mmid-$v 3600 bash -c 'vtbo "$1" "$2" -- perf -b ROCm0 -o MUL_MAT_ID -p "type_a=(q4_K|q5_K|q6_K|q8_0|q5_0|iq4_xs)"' _ p-mmid-$v "$v"
  qstep p-fa-$v 3600 bash -c 'vtbo "$1" "$2" -e GGML_TBO_GCN4=perf -- perf -b ROCm0 -o FLASH_ATTN_EXT -p "hsk=(64|128|256|512)"' _ p-fa-$v "$v"
done

# 6. End to end on the image (M1's speed set: Gemma 4 and Qwen3.6 35B with the hot lists, Qwen3.8 27B plain and with
#    the MTP drafter, peak VRAM), then B6's image under the same conditions as the reference (OUT=$A8/out-b6).
run env TAG=a8 "$D8/../m1/gate.sh" speed
run env TAG=b6ref IMG=b6-ollama:b12734 OUT=$A8/out-b6 "$D8/../m1/gate.sh" speed

# 7. End to end with the variants the image does not carry: Gemma 4 and Qwen3.6 35B, two alternating rounds with the
#    image's own library, same arguments as step 6.
for r in 1 2; do for v in $VARIANTS; do
  [ "$v" = "$IV" ] && continue
  qstep e2e-g-$v-$r 5400 env BIN="$(vbin $v)" bash -c 'benchm "$@"' _ e2e-g-$v-$r 256 ollama+256 $GEMMA $GEMMA_ARGS $L
  qstep e2e-q-$v-$r 5400 env BIN="$(vbin $v)" bash -c 'benchm "$@"' _ e2e-q-$v-$r 256 ollama+256 $Q35 $Q35_ARGS $L
  qstep e2e-g-$IV-$r 5400 bash -c 'benchm "$@"' _ e2e-g-$IV-$r 256 ollama+256 $GEMMA $GEMMA_ARGS $L
  qstep e2e-q-$IV-$r 5400 bash -c 'benchm "$@"' _ e2e-q-$IV-$r 256 ollama+256 $Q35 $Q35_ARGS $L
done; done
echo "RESUME DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
