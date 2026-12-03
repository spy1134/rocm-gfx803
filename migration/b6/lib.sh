# Sourced by the B6 drivers: M1's step machinery (m1/lib.sh -> b3/lib.sh: workspace/gpu-step.sh with the lock, the
# hold and the kernel-log check) with B6's output directory, and helpers that run a dev library in the merged image.
export OUT=${OUT:-$REPO/workspace/scratch/rocm10/b6/out}
. $LLAMA_TREE/migration/m1/lib.sh
SUM=$OUT/summary.txt
B6=$REPO/workspace/scratch/rocm10/b6
D6=$LLAMA_TREE/migration/b6
export B6 D6 SUM
# dtbo LABEL LIB ENV... -- ARGS...: test-backend-ops of the dev build LIB (B6/libs/LIB: its libggml-hip.so and its
# test binary) inside the merged image; LIB=m1img runs the image's own library with the image's test binary.
dtbo() {
  local l=$1 lib=$2 e=(); shift 2
  while [ "$1" != -- ]; do e+=("$1"); shift; done; shift
  . $LLAMA_TREE/container-args.sh; gfx803_gpu_args
  local v=() t=/opt/b1/bin/test-backend-ops
  if [ "$lib" != m1img ]; then
    v=(-v "$B6/libs/$lib/libggml-hip.so:/opt/b1/bin/libggml-hip.so:ro" -v "$B6/libs/$lib/test-backend-ops:/opt/b1/bin/tbo-dev:ro"); t=/opt/b1/bin/tbo-dev
  fi
  echo "image $IMG $(imgid "$IMG"), library $lib $(md5sum "$B6/libs/$lib/libggml-hip.so" | cut -c1-12), env ${e[*]}, load $(cut -d' ' -f1-3 /proc/loadavg)"
  docker run --rm --name b3s-tbo-$l "${GFX803_ARGS[@]}" "${e[@]}" "${v[@]}" -e LD_LIBRARY_PATH=/opt/b1/bin -w /opt/b1/bin \
    --entrypoint "$t" "$IMG" "$@" > "$OUT/tbo-$l.full.log" 2>&1
  local rc=$?
  echo "load after $(cut -d' ' -f1-3 /proc/loadavg)"
  sed 's/\x1b\[[0-9;]*m//g' "$OUT/tbo-$l.full.log" | grep -E 'tests passed|FAIL|us/run' | grep -v 'not supported' | tail -60
  [ "${1:-}" = perf ] || grep -q 'tests passed' "$OUT/tbo-$l.full.log" || return 1
  return $rc
}
export -f dtbo
