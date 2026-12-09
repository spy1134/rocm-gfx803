# Sourced by the B7 drivers: B6's step machinery (b6/lib.sh -> m1/lib.sh -> b3/lib.sh: workspace/gpu-step.sh with the
# lock, the hold and the kernel-log check; the KL tool b3/kld.sh; llmbench through b3/srv.sh) on the B6 image, with
# B7's output directory; dlib LIB: the docker arguments that mount a B7 development library set (B7/libs/LIB: any of
# libggml-base.so.1.0.0, libggml-hip.so, libllama.so.1.0.0) over the image's own; dtbo7 LABEL LIB [-e ...] -- ARGS:
# test-backend-ops of B7/libs/LIB (its libggml-hip.so and test binary) in the B6 image.
export IMG=${IMG:-b6-ollama:b12734}
export OUT=${OUT:-$REPO/workspace/scratch/rocm10/b7/out}
. $LLAMA_TREE/migration/b6/lib.sh
B7=$REPO/workspace/scratch/rocm10/b7
D7=$LLAMA_TREE/migration/b7
export B7 D7
dlib() {
  local d=$B7/libs/$1 f a=""
  for f in libggml-base.so.1.0.0 libggml-hip.so libllama.so.1.0.0; do
    [ -e "$d/$f" ] && a="$a -v $d/$f:/opt/b1/bin/$f:ro"
  done
  echo "$a"
}
export -f dlib
dtbo7() {
  local l=$1 lib=$2 e=(); shift 2
  while [ "$1" != -- ]; do e+=("$1"); shift; done; shift
  . $LLAMA_TREE/container-args.sh; gfx803_gpu_args
  local d=$B7/libs/$lib
  echo "image $IMG $(imgid "$IMG"), library $lib $(md5sum "$d/libggml-hip.so" | cut -c1-12), env ${e[*]}, load $(cut -d' ' -f1-3 /proc/loadavg)"
  docker run --rm --name b3s-tbo7-$l "${GFX803_ARGS[@]}" "${e[@]}" -v "$d/libggml-hip.so:/opt/b1/bin/libggml-hip.so:ro" \
    -v "$d/test-backend-ops:/opt/b1/bin/tbo-dev:ro" -e LD_LIBRARY_PATH=/opt/b1/bin -w /opt/b1/bin \
    --entrypoint /opt/b1/bin/tbo-dev "$IMG" "$@" > "$OUT/tbo-$l.full.log" 2>&1
  local rc=$?
  echo "load after $(cut -d' ' -f1-3 /proc/loadavg)"
  sed 's/\x1b\[[0-9;]*m//g' "$OUT/tbo-$l.full.log" | grep -E 'tests passed|FAIL|us/run' | grep -v 'not supported' | tail -60
  [ "${1:-}" = perf ] || grep -q 'tests passed' "$OUT/tbo-$l.full.log" || return 1
  return $rc
}
export -f dtbo7
