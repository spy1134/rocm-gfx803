#!/bin/bash
# run-stage.sh STAGE [fa|perf|all]: one build of the HIP backend on the card. STAGE is a directory under
# workspace/scratch/rocm10/b5/libs/ holding libggml-hip.so (a dev build after one more ported patch), "b1" for the
# B1 image's own, unpatched library, or "image" for the B5 image's own build (IMG=b5-ollama:b12734; its
# test-backend-ops carries the extra cases itself). Exits 75/76 as lib.sh's step does (card refused / GPU message).
#   fa    FLASH_ATTN_EXT, ROCm0 against the CPU: the stock cases plus the extra gfx803 cases (GGML_TBO_GCN4=eval),
#         under rocprof's kernel statistics, so the log also says which attention kernels ran and how often
#         FILTER=<regex> limits the cases to those whose parameters match (test-backend-ops -p)
#   perf  the attention perf set of the patch headers (GGML_TBO_GCN4=perf), as a speed step
. $LLAMA_B5_TREE/migration/b5/lib.sh
STG=$1 what=${2:-all}
case $STG in
  b1)    export TBOX=$B/libs/tbo-x/test-backend-ops; X=/opt/b1/bin/test-backend-ops-x ;;
  image) X=/opt/b1/bin/test-backend-ops ;;
  *)     export LIBHIP=$B/libs/$STG/libggml-hip.so TBOX=$B/libs/tbo-x/test-backend-ops; X=/opt/b1/bin/test-backend-ops-x ;;
esac
tag=$STG; [ "$STG" = image ] && tag=$(echo "$IMG" | cut -d: -f1)
export X
P=$OUT/prof/$STG; mkdir -p "$P"; chmod 777 "$P"; export P
fa() {
  # shellcheck disable=SC2046,SC2086
  docker run --rm --name "b5tbo$$" $GFX803_ARGS_STR $(lib_mounts) -e GGML_TBO_GCN4=eval -e LD_LIBRARY_PATH=/opt/b1/bin \
    -v "$P:/o" -e HOME=/o -w /opt/b1/bin --entrypoint /opt/rocm/bin/rocprof "$IMG" --stats -o /o/fa.csv \
    "$X" test -b ROCm0 -o FLASH_ATTN_EXT ${FILTER:+-p "$FILTER"}
  local rc=$?
  echo "== attention kernels (name, calls, total ns):"
  grep -E 'flash_attn|fattn' "$P"/fa.stats.csv | awk -F'",' '{print substr($1, 2, 90) "," $2}' | cut -d, -f1-3
  return $rc
}
export -f fa
if [ "$what" = all ] || [ "$what" = fa ]; then
  export FILTER
  step "fa-$tag" 7200 bash -c 'fa'
  grep -a 'tests passed' "$OUT/fa-$tag.log" | tail -1
  grep -a 'FAIL' "$OUT/fa-$tag.log" | grep -av 'Failing tests' | head -20
fi
if [ "$what" = all ] || [ "$what" = perf ]; then
  speed_step "perf-$tag" 3600 bash -c 'docker run --rm --name "b5tbo$$" $GFX803_ARGS_STR $(lib_mounts) -e GGML_TBO_GCN4=perf -e LD_LIBRARY_PATH=/opt/b1/bin -w /opt/b1/bin --entrypoint "$X" "$IMG" perf -b ROCm0 -o FLASH_ATTN_EXT'
fi
