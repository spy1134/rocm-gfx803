# Sourced by the B5 drivers. Same rules as B1's lib.sh: every command that touches the card runs under the shared
# GPU lock, one step per lock hold; step NAME SECS CMD... runs CMD once (OUT/NAME.done marks it finished), logs to
# OUT/NAME.log, records VRAM and load average at start and end, checks the kernel log afterwards and stops the
# driver at the first GPU fault.
#
# Runtime: the B1 image (unpatched b12734) by default. LIBHIP=<path to libggml-hip.so> mounts that library over the
# image's, so a dev build of the HIP backend runs with the image's tools and libraries; TBOX=<path> mounts a dev
# test-backend-ops (with the extra gfx803 attention cases) as /opt/b1/bin/test-backend-ops-x.
R=$REPO
H=$LLAMA_B5_TREE/migration/b5
B=$R/workspace/scratch/rocm10/b5
B1=$R/workspace/scratch/rocm10/b1
IMG=${IMG:-b1-ollama:b12734}
LOCK=$R/workspace/gpu.lock
OUT=${OUT:-$B/out}
SUM=$OUT/summary.txt
mkdir -p "$OUT"
export R H B B1 IMG LOCK OUT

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
faults() {
  journalctl -k --since "$1" --no-pager 2>/dev/null |
    grep -iE 'amdgpu.*(fault|timeout|reset|evict)|ring .* timeout|VM_CONTEXT|trap true|GPU reset|pin failed|Failed to pin'
}
export -f vram desktop
FAILS=0
step() {
  local name=$1 secs=$2; shift 2
  [ -e "$OUT/$name.done" ] && return 0
  local since t0 rc f st load
  since=$(date '+%F %T'); t0=$(date +%s)
  flock "$LOCK" bash -c 'echo "start $(date +%T) vram $(vram) MiB load $(cut -d" " -f1-3 /proc/loadavg) desktop $(desktop) libhip ${LIBHIP:-image}"; exec timeout "$0" "$@"' "$secs" "$@" > "$OUT/$name.log" 2>&1
  rc=$?
  # timeout stops the docker client, not the container it started.
  docker ps -q --filter name='^b5[a-z]' | xargs -r docker rm -f >/dev/null
  load=$(cut -d' ' -f1-3 /proc/loadavg)
  echo "end $(date +%T) vram $(vram) MiB load $load" >> "$OUT/$name.log"
  f=$(faults "$since")
  if [ -n "$f" ]; then
    { echo "FAULT $name rc=$rc ($(( $(date +%s) - t0 )) s): STOPPING"; echo "$f" | tail -8; } | tee -a "$SUM"
    exit 2
  fi
  if [ $rc = 0 ]; then st=ok; else st=FAILED; FAILS=$((FAILS+1)); fi
  echo "$(date +%T) $st $name rc=$rc $(( $(date +%s) - t0 ))s $(head -1 "$OUT/$name.log" | cut -d' ' -f5-) load_after=$load :: $(grep -av '^\s*$\|^end ' "$OUT/$name.log" | tail -1 | cut -c1-300)" | tee -a "$SUM"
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
# speed_step NAME SECS CMD...: as step, for a speed measurement. Waits up to 30 minutes for a 1-minute load average
# of at most 4 before it queues for the lock; after that it runs anyway. Inside the lock it records the load at the
# start and the end of the run: the log's last line says "quiet" when both were at most 4, else "CONTENDED".
speed_step() {
  local name=$1 secs=$2; shift 2
  [ -e "$OUT/$name.done" ] && return 0
  local t_end=$(( $(date +%s) + 1800 ))
  while ! quiet && [ "$(date +%s)" -lt $t_end ]; do sleep 20; done
  step "$name" "$secs" bash -c '
    s=$(cut -d" " -f1 /proc/loadavg); "$@"; rc=$?; e=$(cut -d" " -f1 /proc/loadavg)
    if awk -v s="$s" -v e="$e" "BEGIN { exit !(s <= 4.0 && e <= 4.0) }"; then q=quiet; else q=CONTENDED; fi
    echo "speed load1 start $s end $e: $q"; exit $rc' _ "$@"
}
export -f load1 quiet
