#!/bin/bash
# run-stage.sh STAGE [fa|perf|all]: one build of the HIP backend on the card. STAGE is a directory under
# workspace/scratch/rocm10/b5/libs/ holding libggml-hip.so (a dev build after one more ported patch), or "b1" for
# the B1 image's own, unpatched library.
#   fa    FLASH_ATTN_EXT, ROCm0 against the CPU: the stock cases plus the extra gfx803 cases (GGML_TBO_GCN4=eval),
#         under rocprof's kernel statistics, so the log also says which attention kernels ran and how often
#         FILTER=<regex> limits the cases to those whose parameters match (test-backend-ops -p)
#   perf  the attention perf set of the patch headers (GGML_TBO_GCN4=perf), as a speed step
. $LLAMA_B5_TREE/migration/b5/lib.sh
STG=$1 what=${2:-all}
[ "$STG" = b1 ] || export LIBHIP=$B/libs/$STG/libggml-hip.so
export TBOX=$B/libs/tbo-x/test-backend-ops
P=$OUT/prof/$STG; mkdir -p "$P"; chmod 777 "$P"; export P
fa() {
  # shellcheck disable=SC2046,SC2086
  docker run --rm --name "b5tbo$$" $GFX803_ARGS_STR $(lib_mounts) -e GGML_TBO_GCN4=eval -e LD_LIBRARY_PATH=/opt/b1/bin \
    -v "$P:/o" -e HOME=/o -w /opt/b1/bin --entrypoint /opt/rocm/bin/rocprof "$IMG" --stats -o /o/fa.csv \
    /opt/b1/bin/test-backend-ops-x test -b ROCm0 -o FLASH_ATTN_EXT ${FILTER:+-p "$FILTER"}
  local rc=$?
  echo "== attention kernels (name, calls, total ns):"
  grep -E 'flash_attn|fattn' "$P"/fa.stats.csv | awk -F'",' '{print substr($1, 2, 90) "," $2}' | cut -d, -f1-3
  return $rc
}
export -f fa
if [ "$what" = all ] || [ "$what" = fa ]; then
  export FILTER
  step "fa-$STG" 7200 bash -c 'fa'
  grep -a 'tests passed' "$OUT/fa-$STG.log" | tail -1
  grep -a 'FAIL' "$OUT/fa-$STG.log" | grep -av 'Failing tests' | head -20
fi
if [ "$what" = all ] || [ "$what" = perf ]; then
  speed_step "perf-$STG" 3600 bash -c 'TBO_ENV="-e GGML_TBO_GCN4=perf" tbo x perf -b ROCm0 -o FLASH_ATTN_EXT'
fi
