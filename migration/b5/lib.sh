# Sourced by the B5 drivers. Every card step runs through the shared wrapper workspace/gpu-step.sh, one container
# per call: it takes gpu.lock, refuses while workspace/gpu.hold exists (exit 75), and sets the hold when the kernel
# log shows a GPU message during the step (exit 76). step NAME SECS CMD... runs CMD once that way (OUT/NAME.done
# marks it finished), logs to OUT/NAME.log with VRAM, load average and desktop state at start and end, and stops the
# driver on 75 or 76. All B5 card steps are heavy (GPU_HEAVY=1: attention sweeps, perf sets, model loads); the
# wrapper refuses them while workspace/gpu.noheavy exists and a desktop session owns the monitors.
#
# Runtime: the B1 image (unpatched b12734) by default. LIBHIP=<path to libggml-hip.so> mounts that library over the
# image's, so a dev build of the HIP backend runs with the image's tools and libraries; TBOX=<path> mounts a dev
# test-backend-ops (with the extra gfx803 attention cases) as /opt/b1/bin/test-backend-ops-x.
R=$REPO
H=$LLAMA_B5_TREE/migration/b5
B=$R/workspace/scratch/rocm10/b5
B1=$R/workspace/scratch/rocm10/b1
IMG=${IMG:-b1-ollama:b12734}
GPUSTEP=$R/workspace/gpu-step.sh
OUT=${OUT:-$B/out}
SUM=$OUT/summary.txt
mkdir -p "$OUT"
export R H B B1 IMG GPUSTEP OUT

. $LLAMA_B5_TREE/container-args.sh
gfx803_gpu_args
lib_mounts() {  # prints the extra docker -v arguments for LIBHIP / TBOX
  [ -n "${LIBHIP:-}" ] && printf -- '-v %s:/opt/b1/bin/libggml-hip.so:ro ' "$LIBHIP"
  [ -n "${TBOX:-}" ] && printf -- '-v %s:/opt/b1/bin/test-backend-ops-x:ro ' "$TBOX"
  return 0
}
GFX803_ARGS_STR="${GFX803_ARGS[*]}"
export GFX803_ARGS_STR LIBHIP TBOX
export -f lib_mounts

vram() { awk '{printf "%d", $1/1048576}' /sys/class/drm/card1/device/mem_info_vram_used; }
desktop() {  # which desktop session holds the card
  if pgrep -x plasmashell >/dev/null; then echo KDE; elif pgrep -x labwc >/dev/null; then echo labwc; else echo none; fi
}
# vram_watch CONTAINER: runs in the background while CONTAINER lives; prints the peak whole-card VRAM when it ends and
# kills the container if the card goes above VRAM_LIMIT MiB (default 8050), before the desktop's framebuffers fail.
vram_watch() {
  local c=$1 peak=0 v lim=${VRAM_LIMIT:-8050} i
  for i in $(seq 60); do docker ps -q -f "name=^$c\$" | grep -q . && break; sleep 1; done
  while docker ps -q -f "name=^$c\$" | grep -q .; do
    v=$(vram); [ "$v" -gt "$peak" ] && peak=$v
    if [ "$v" -gt "$lim" ]; then echo "vram_watch: $v MiB > $lim, killing $c"; docker kill "$c" >/dev/null; break; fi
    sleep 1
  done
  echo "vram_watch: peak $peak MiB ($c)"
}
export -f vram desktop vram_watch
FAILS=0
step() {
  local name=$1 secs=$2; shift 2
  [ -e "$OUT/$name.done" ] && return 0
  local t0 rc st load
  t0=$(date +%s)
  { echo "start $(date +%T) vram $(vram) MiB load $(cut -d' ' -f1-3 /proc/loadavg) desktop $(desktop) libhip ${LIBHIP:-image}"
    GPU_HEAVY=1 "$GPUSTEP" "$secs" "$@"; } > "$OUT/$name.log" 2>&1
  rc=$?
  # timeout inside the wrapper stops the docker client, not the container it started.
  docker ps -q --filter name='^b5[a-z]' | xargs -r docker rm -f >/dev/null
  load=$(cut -d' ' -f1-3 /proc/loadavg)
  echo "end $(date +%T) vram $(vram) MiB load $load" >> "$OUT/$name.log"
  case $rc in
    75) echo "$(date +%T) NOT RUN $name (gpu-step refused: hold or desktop): STOPPING" | tee -a "$SUM"; exit 75 ;;
    76) { echo "$(date +%T) GPU MESSAGE during $name, hold set: STOPPING"; grep -a 'gpu-step' "$OUT/$name.log" | tail -6; } | tee -a "$SUM"; exit 76 ;;
  esac
  if [ $rc = 0 ]; then st=ok; else st=FAILED; FAILS=$((FAILS+1)); fi
  echo "$(date +%T) $st $name rc=$rc $(( $(date +%s) - t0 ))s $(head -1 "$OUT/$name.log" | cut -d' ' -f5-) load_after=$load :: $(grep -av '^\s*$\|^end \|^gpu-step: end' "$OUT/$name.log" | tail -1 | cut -c1-300)" | tee -a "$SUM"
  [ $st = ok ] && touch "$OUT/$name.done"
  return 0
}
tbo() {  # test-backend-ops in the runtime image; first arg may be "x" for the dev binary with the extra cases
  local bin=/opt/b1/bin/test-backend-ops
  [ "$1" = x ] && { bin=/opt/b1/bin/test-backend-ops-x; shift; }
  # shellcheck disable=SC2046,SC2086
  docker run --rm --name "b5tbo$$" $GFX803_ARGS_STR $(lib_mounts) ${TBO_ENV:-} -e LD_LIBRARY_PATH=/opt/b1/bin \
    -w /opt/b1/bin --entrypoint "$bin" "$IMG" "$@"
}
export -f tbo
load1() { cut -d' ' -f1 /proc/loadavg; }
quiet() { awk -v l="$(load1)" 'BEGIN { exit !(l <= 4.0) }'; }
# speed_step NAME SECS CMD...: as step, for a speed measurement. Waits up to QUIET_WAIT seconds (default 30 minutes)
# for a 1-minute load average of at most 4 before it queues for the card; after that it runs anyway. Inside the lock it records the load at the
# start and the end of the run: the log's last line says "quiet" when both were at most 4, else "CONTENDED".
speed_step() {
  local name=$1 secs=$2; shift 2
  [ -e "$OUT/$name.done" ] && return 0
  local t_end=$(( $(date +%s) + ${QUIET_WAIT:-1800} ))
  while ! quiet && [ "$(date +%s)" -lt $t_end ]; do sleep 20; done
  step "$name" "$secs" bash -c '
    s=$(cut -d" " -f1 /proc/loadavg); "$@"; rc=$?; e=$(cut -d" " -f1 /proc/loadavg)
    if awk -v s="$s" -v e="$e" "BEGIN { exit !(s <= 4.0 && e <= 4.0) }"; then q=quiet; else q=CONTENDED; fi
    echo "speed load1 start $s end $e: $q, desktop session $(desktop)"; exit $rc' _ "$@"
}
export -f load1 quiet
