#!/bin/bash
# stest.sh LIB [OPS]: correctness on the card, ROCm0 against the CPU, with the dev library LIB (b2img = the B2 image's
# own): test-backend-ops built with the B4 extra cases (migration/b4/tbo-b4-cases.diff, GGML_TBO_B4=eval), the ops
# the B4 patches touch (default MUL_MAT, MUL_MAT_ID, GATED_DELTA_NET), one card step per op.
. "$(dirname "$0")/lib.sh"
lib=$1; shift; l=$lib; [ "$lib" = b2img ] && l=
for op in ${*:-MUL_MAT MUL_MAT_ID GATED_DELTA_NET}; do
  export DENV="-v $B/libs/test-backend-ops-b4:/opt/b1/bin/test-backend-ops:ro -e GGML_TBO_B4=eval"
  step "t-$op-$lib" 3000 bash -c "tbo b2-ollama:b12734 '$l' test -b ROCm0 -o $op"
done
