#!/bin/bash
# s141.sh: patch 141 on the card. MUL_MAT_ID of test-backend-ops, ROCm0 against the CPU, with the B3 build's
# test binary: its measurement-only switch B3_SKIP_IDS_MMVQ lets the cases with ids of -1 run on ROCm0 when every
# MUL_MAT_ID of the case is quantized and has at most 4 tokens (the matrix-vector kernels 141 changes), and it adds
# skipped-id cases at the expert shapes of Gemma 4 and Qwen3.6 35B. Once with the B2 library (no 141: the -1 cases
# would index before the weights, so they run only with 141), once with B3's.
export IMG=b2-ollama:b12734  # the scratch build's binaries are mounted over the image's /opt/b1/bin
. $LLAMA_B12973_TREE/migration/b9/drv/b3/lib.sh
BIN=$B/bin
tbo() {  # LABEL ENV...
  local l=$1 rc; shift
  . $LLAMA_B12973_TREE/container-args.sh; gfx803_gpu_args
  docker run --rm --name b9-tbo-$l "${GFX803_ARGS[@]}" "$@" -v "$BIN:/opt/b1/bin:ro" -e LD_LIBRARY_PATH=/opt/b1/bin \
    -w /opt/b1/bin --entrypoint /opt/b1/bin/test-backend-ops "$IMG" -o MUL_MAT_ID -b ROCm0 2>&1 | tee "$OUT/t141-$l.full.log" |
    grep -E 'Backend|tests passed|FAIL|skip=1' | grep -vE 'not supported' | tail -400
  rc=${PIPESTATUS[0]}
  grep -q 'tests passed' "$OUT/t141-$l.full.log" || return 1
  return "$rc"
}
export -f tbo; export BIN
step t141-b3 1800 bash -c 'tbo b3 -e B3_SKIP_IDS_MMVQ=1'
echo "S141B DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
