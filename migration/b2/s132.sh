#!/bin/bash
# Patch 132's measurement: test-backend-ops MUL_MAT cases with f16 weights (ROCm0 against the CPU), every case's NMSE
# printed (TBO_PRINT_ERR, a test-only option of the copy in workspace/scratch/rocm10/b2/tbo138), with the unpatched
# B1 library and with the B2 library. The images preload the gfx803 SGEMM shim, as in use.
. "$(dirname "$0")/lib.sh"
. $LLAMA_TREE/container-args.sh; gfx803_gpu_args
export GFX803_ARGS_STR="${GFX803_ARGS[*]}"
run() {  # image
  # shellcheck disable=SC2086
  docker run --rm --name b2s-t132 $GFX803_ARGS_STR -e LD_LIBRARY_PATH=/opt/b1/bin -e TBO_PRINT_ERR=1 -w /opt/b1/bin \
    -v $B/tbo138:/t:ro --entrypoint /t/test-backend-ops-err "$1" test -b ROCm0 -o MUL_MAT -p 'type_a=f16'
}
export -f run
step t132-b1 3600 bash -c 'run b1-ollama:b12734'
step t132-b2 3600 bash -c 'run b2-ollama:b12734'
