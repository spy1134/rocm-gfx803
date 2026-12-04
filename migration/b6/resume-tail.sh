#!/bin/bash
# resume-tail.sh: resume.sh with step 7 run directly (xover.sh and run-stage.sh take the card lock per step
# themselves). Every card step B6 still owes, in order, as one detached queue. Run it headless (no desktop
# session, gpu.noheavy absent): most steps load a model or measure speed. Each step goes through workspace/gpu-step.sh
# (lib.sh's step / qstep: lock, hold, kernel-log check); a step with a .done marker is skipped, so a rerun continues
# where the last one stopped. A hold (75) or a GPU message (76) stops the queue.
#   setsid nohup migration/b6/resume.sh > $B6/resume.out 2>&1 &
# Inputs: image b6-ollama:b12734 (Dockerfile.b6), dev libraries in $B6/libs (b6b = every B6 port plus the
# measurement-only test cases; 103-133 = 103 and 133 only; m1img = the M1 image's own library).
. $LLAMA_TREE/migration/b6/lib.sh
set -o pipefail
G=$B6/gate; mkdir -p "$G"
run() { "$@" || { rc=$?; [ $rc = 75 ] || [ $rc = 76 ] && { echo "RESUME STOPPED rc=$rc at: $*" | tee -a "$SUM"; exit $rc; }; }; }

# 1. Correctness of the dev library with every port (also queue-t3.sh), then the skipped-id and masked-row sets and
#    the bit identity of the fusions against the 103+133 library (one-token logits, KLD 0 expected).
run "$D6/queue-t2.sh" b6b 103-133

# 2. The gate on the B6 image: every op, KL set (same commands and references as M1), risky sets, speed table with
#    peak VRAM.
for m in check risky speed; do run env TAG=b6 OUT=$G IMG=b6-ollama:b12734 "$D6/../m1/gate.sh" $m; done

# 3. B5's owed masked-row run with B2's test binary (138's guards on the merged kernels).
step t138-b6 7200 bash -c '. $LLAMA_TREE/container-args.sh; gfx803_gpu_args
  docker run --rm --name t138-mask "${GFX803_ARGS[@]}" -e LD_LIBRARY_PATH=/opt/b1/bin -e TBO_MASKED_ROWS=7 \
    -w /opt/b1/bin -v $R/workspace/scratch/rocm10/b2/tbo138:/t:ro --entrypoint /t/test-backend-ops-masked \
    b6-ollama:b12734 test -b ROCm0 -o FLASH_ATTN_EXT 2>&1 | grep -E "tests passed|FAIL" | tail -20'

# 4. Which fusions fire in a one-token graph (diagnostic build of 103-115, GGML_CUDA_DEBUG): Gemma 4 (why its GLU
#    gate/up fusion does not run) and Qwen3.6 35B. 116's and 122's kernels show by name in step 5's B6 profiles.
run "$D6/queue-diag2.sh"

# 5. Profiles of a generated token (llama-server under rocprof): the 35B on the baseline and M1 images (Gemma's pair
#    is done), then both models on the B6 image; the 27B's layer placement on B1, B4 and M1 (explains its gen loss).
run "$D6/queue-prof3.sh"
run "$D6/queue-prof4.sh"
step ps-g-b6 2400 env EXTRA_FIT=256 "$D6/profsrv.sh" g-b6s b6-ollama:b12734 /opt/b1/bin/llama-server gemma $L
step ps-q-b6 2400 env EXTRA_FIT=256 "$D6/profsrv.sh" q-b6s b6-ollama:b12734 /opt/b1/bin/llama-server q35 $L
run "$D6/queue-prof.sh"

# 6. Op measurements (speed: headless, load <= 4). 103: one-column MUL_MAT, M1 library against b6b. 100: q4_K, q5_K,
#    q6_K at 8192x2048 and 4096x14336, n 32-127, b4's tile table (M1 library) against b6b's list (GGML_TBO_GCN4=p100).
#    133: attention at Gemma 4's head sizes 256 and 512, 103-133 against M1 (the tile kernels' spills moved).
for lib in m1img b6b; do
  qstep p103-$lib 3600 bash -c 'dtbo "$1" "$2" -- perf -b ROCm0 -o MUL_MAT -p "n=1,"' _ p103-$lib $lib
  qstep p100-$lib 3600 bash -c 'dtbo "$1" "$2" -e GGML_TBO_GCN4=p100 -- perf -b ROCm0 -o MUL_MAT' _ p100-$lib $lib
done
for lib in m1img 103-133; do
  qstep pfa-$lib 3600 bash -c 'dtbo "$1" "$2" -e GGML_TBO_GCN4=perf -- perf -b ROCm0 -o FLASH_ATTN_EXT -p "hsk=(256|512)"' _ pfa-$lib $lib
done

# 7. Crossover of the gfx803 prompt attention kernels (129-131) against the merged tile kernel, with 1-3 query rows
#    and the 27B's shape in the list (b6b carries both), then B5's crossover table with the merged library.
run env XLIB=$B6/libs/b6b "$D6/../m1/xover.sh"
run bash -c 'mkdir -p $REPO/workspace/scratch/rocm10/b5/libs/b6 &&
  cp $B6/libs/b6b/libggml-hip.so $REPO/workspace/scratch/rocm10/b5/libs/b6/ &&
  cd $LLAMA_B5_TREE/migration/b5 && ./run-stage.sh b6 perf'

# 8. With/without pairs on the B6 image, end to end (bench3, the gate's arguments): 112/146's overlap
#    (LLAMA_MOE_OVERLAP=0) and 139's host-read event (GGML_SCHED_HOST_READ_EVENT=0), Gemma 4 and Qwen3.6 35B, two
#    alternating rounds.
export IMG=b6-ollama:b12734
for r in 1 2; do for v in on ovl0 ev0; do
  case $v in on) X="";; ovl0) X="-e LLAMA_MOE_OVERLAP=0";; ev0) X="-e GGML_SCHED_HOST_READ_EVENT=0";; esac
  qstep ab-g-$v-$r 3600 env EXTRA_ENV="$X" bash -c 'benchm "$@"' _ ab-g-$v-$r 256 ollama+256 $GEMMA $GEMMA_ARGS $L
  qstep ab-q-$v-$r 3600 env EXTRA_ENV="$X" bash -c 'benchm "$@"' _ ab-q-$v-$r 256 ollama+256 $Q35 $Q35_ARGS $L
done; done
echo "RESUME DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
