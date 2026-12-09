# Sourced by the A8 drivers: M1's step machinery (m1/lib.sh -> b3/lib.sh: workspace/gpu-step.sh with the lock, the
# hold and the kernel-log check; B3's server and KL divergence helpers) pointed at the A8 image and A8's output
# directory, and helpers that run one of the compiler-flag variants of libggml-hip.so in that image.
export IMG=${IMG:-a8-ollama:b12734-r3}
export OUT=${OUT:-$REPO/workspace/scratch/rocm10/a8/out}
. $LLAMA_TREE/migration/m1/lib.sh
SUM=$OUT/summary.txt
A8=$REPO/workspace/scratch/rocm10/a8
D8=$LLAMA_TREE/migration/a8
export A8 D8 SUM
# $A8/bin-<variant>: the image's /opt/b1/bin with that variant's libggml-hip.so (prepare-bins.sh); kld.sh, srv.sh and
# vtbo mount it over /opt/b1/bin, so only the device code differs from the image's own run.
vbin() { echo "$A8/bin-$1"; }
# vtbo LABEL VARIANT ENV... -- ARGS...: test-backend-ops from the variant's bin directory, ROCm0 against the CPU.
vtbo() {
  local l=$1 v=$2 e=(); shift 2
  while [ "$1" != -- ]; do e+=("$1"); shift; done; shift
  . $LLAMA_TREE/container-args.sh; gfx803_gpu_args
  echo "image $IMG $(imgid "$IMG"), variant $v $(md5sum "$(vbin "$v")/libggml-hip.so" | cut -c1-12) flags [$(cat "$A8/libs/$v/flags.txt")], env ${e[*]}, load $(cut -d' ' -f1-3 /proc/loadavg)"
  # a perf run holds the card with single dispatches of seconds; a desktop session that starts meanwhile would time
  # out its ring behind them (the 2026-12-01 reset storms), so the container is stopped the moment one appears
  local w=
  if [ "${1:-}" = perf ]; then
    ( while sleep 2; do desktop_up && { docker kill b3s-tbo-$l >/dev/null 2>&1; echo "desktop session: perf run stopped"; break; }; done ) & w=$!
  fi
  docker run --rm --name b3s-tbo-$l "${GFX803_ARGS[@]}" "${e[@]}" -v "$(vbin "$v"):/opt/b1/bin:ro" \
    -e LD_LIBRARY_PATH=/opt/b1/bin -w /opt/b1/bin --entrypoint /opt/b1/bin/test-backend-ops "$IMG" "$@" > "$OUT/tbo-$l.full.log" 2>&1
  local rc=$?
  [ -n "$w" ] && { kill "$w" 2>/dev/null; wait "$w" 2>/dev/null; }
  sed 's/\x1b\[[0-9;]*m//g' "$OUT/tbo-$l.full.log" | grep -E 'tests passed|FAIL|us/run' | grep -v 'not supported' | tail -60
  [ "${1:-}" = perf ] || grep -q 'tests passed' "$OUT/tbo-$l.full.log" || return 1
  return $rc
}
export -f vbin vtbo
