# Sourced by the B4 drivers. Every command that touches the card runs under the
# shared GPU lock, one step per lock hold, so other jobs on the card get turns.
# step NAME SECS CMD...: runs CMD once (OUT/NAME.done marks it finished), logs to
# OUT/NAME.log, checks the kernel log afterwards and stops the driver at the
# first GPU fault.
R=$REPO
H=$LLAMA_B4_TREE/migration/b4
B=$R/workspace/scratch/rocm10/b4
IMG=${IMG:-b2-ollama:b12734}
LOCK=$R/workspace/gpu.lock
OUT=${OUT:-$B/out}
SUM=$OUT/summary.txt
mkdir -p "$OUT"
export R H B IMG LOCK OUT

vram() { awk '{printf "%d", $1/1048576}' /sys/class/drm/card1/device/mem_info_vram_used; }
faults() {
  journalctl -k --since "$1" --no-pager 2>/dev/null |
    grep -iE 'amdgpu.*(fault|timeout|reset|evict)|ring .* timeout|VM_CONTEXT|trap true|GPU reset|pin failed|Failed to pin'
}
FAILS=0
export NAMEPFX=b4s
step() {
  # Every card step goes through workspace/gpu-step.sh (lock, hold, kernel-log check): one container per call,
  # marked heavy, so it is refused while gpu.hold exists or a desktop session is up. Exit 75 (not run) or 76 (GPU
  # message, hold set) stops the driver; a 76 step is never repeated.
  local name=$1 secs=$2; shift 2
  [ -e "$OUT/$name.done" ] && return 0
  local t0 rc st load
  t0=$(date +%s)
  GPU_HEAVY=${GPU_HEAVY:-1} "$R/workspace/gpu-step.sh" "$secs" "$@" > "$OUT/$name.log" 2>&1
  rc=$?
  # timeout stops the docker client, not the container it started.
  docker ps -q --filter name='^b4s-' --filter name='^b4srv$' | xargs -r docker rm -f >/dev/null
  load=$(cut -d' ' -f1-3 /proc/loadavg)
  if [ $rc = 75 ]; then
    echo "$(date +%T) NOT RUN $name: $(grep -a 'gpu-step: NOT RUN' "$OUT/$name.log" | head -1) -- driver stopped" | tee -a "$SUM"
    exit 75
  fi
  if [ $rc = 76 ]; then
    { echo "FAULT $name ($(( $(date +%s) - t0 )) s): GPU message during the step, hold set, driver stopped; do not repeat"
      grep -a -A5 'GPU MESSAGE' "$OUT/$name.log"; } | tee -a "$SUM"
    exit 76
  fi
  if [ $rc = 0 ]; then st=ok; else st=FAILED; FAILS=$((FAILS+1)); fi
  echo "$(date +%T) $st $name rc=$rc $(( $(date +%s) - t0 ))s load_after=$load :: $(grep -av '^\s*$\|^gpu-step: end' "$OUT/$name.log" | tail -1 | cut -c1-300)" | tee -a "$SUM"
  [ $st = ok ] && touch "$OUT/$name.done"
  return 0
}
# Speed numbers count only when the one-minute load average is at most 4 at the start and the end of the step.
load1() { cut -d' ' -f1 /proc/loadavg; }
quiet() { awk -v l="$(load1)" 'BEGIN { exit !(l <= 4.0) }'; }
# devlib NAME: docker arguments that put the dev library libs/NAME/libggml-hip.so in place of the image's.
devlib() { echo "-v $B/libs/$1/libggml-hip.so:/opt/b1/bin/libggml-hip.so:ro"; }
. $LLAMA_TREE/container-args.sh; gfx803_gpu_args
export GFX803_ARGS_STR="${GFX803_ARGS[*]}"
export -f load1 quiet devlib
# waitquiet [SECS]: wait (default up to 20 min) for the one-minute load average to drop to 4 before a speed step.
waitquiet() { local t=0; while ! quiet && [ $t -lt "${1:-${WAITQ:-1200}}" ]; do sleep 15; t=$((t+15)); done; }
# tbo IMG DEVLIB ARGS...: test-backend-ops from the image with the dev library DEVLIB (empty = the image's own), load
# average printed before and after.
tbo() {
  local img=$1 lib=$2; shift 2
  echo "load before $(cut -d' ' -f1-3 /proc/loadavg)"
  # shellcheck disable=SC2046,SC2086
  docker run --rm --name b4s-tbo-$$ $GFX803_ARGS_STR ${DENV:-} $( [ -n "$lib" ] && devlib "$lib" ) \
    -e LD_LIBRARY_PATH=/opt/b1/bin -w /opt/b1/bin --entrypoint /opt/b1/bin/test-backend-ops "$img" "$@"
  local rc=$?
  echo "load after $(cut -d' ' -f1-3 /proc/loadavg)"
  return $rc
}
export -f waitquiet tbo
# lbench LIB MODEL ARGS...: llama-bench from the image IMG with the dev library LIB (empty = the image's own), model
# path under $R/ollama, JSON-free markdown table on stdout; load average printed before and after.
lbench() {
  local lib=$1 m=$2; shift 2
  echo "load before $(cut -d' ' -f1-3 /proc/loadavg) vram $(vram) MiB"
  # shellcheck disable=SC2046,SC2086
  docker run --rm --name b4s-lb-$$ $GFX803_ARGS_STR ${DENV:-} $( [ -n "$lib" ] && devlib "$lib" ) \
    -v "$R/ollama:$R/ollama:ro" -e LD_LIBRARY_PATH=/opt/b1/bin -w /opt/b1/bin --entrypoint /opt/b1/bin/llama-bench "$IMG" \
    -m "$R/ollama/$m" "$@"
  local rc=$?
  echo "load after $(cut -d' ' -f1-3 /proc/loadavg)"
  return $rc
}
export -f lbench
