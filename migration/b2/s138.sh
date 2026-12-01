#!/bin/bash
# Patch 138's reproducer: FLASH_ATTN_EXT cases of test-backend-ops (ROCm0 against the CPU) with every 7th query row
# fully masked (TBO_MASKED_ROWS, a test-only option of the test-backend-ops copy in workspace/scratch/rocm10/b2/tbo138),
# with the unpatched B1 library and with the B2 library.
. "$(dirname "$0")/lib.sh"
. $LLAMA_TREE/container-args.sh; gfx803_gpu_args
export GFX803_ARGS_STR="${GFX803_ARGS[*]}"
run() {  # image
  # shellcheck disable=SC2086
  docker run --rm --name b2s-t138 $GFX803_ARGS_STR -e LD_LIBRARY_PATH=/opt/b1/bin -e TBO_MASKED_ROWS=7 -w /opt/b1/bin \
    -v $B/tbo138:/t:ro --entrypoint /t/test-backend-ops-masked "$1" test -b ROCm0 -o FLASH_ATTN_EXT
}
export -f run
step t138-b1 7200 bash -c 'run b1-ollama:b12734'
step t138-b2 7200 bash -c 'run b2-ollama:b12734'
for s in b1 b2; do echo "$s: $(grep -a 'tests passed' $OUT/t138-$s.log | tail -1) failing: $(grep -ac FAIL $OUT/t138-$s.log)"; done
