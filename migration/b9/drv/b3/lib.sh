# Sourced by the B3 drivers. Every command that touches the card runs under the
# shared GPU lock, one step per lock hold, so other jobs on the card get turns.
# step NAME SECS CMD...: runs CMD once (OUT/NAME.done marks it finished), logs to
# OUT/NAME.log, checks the kernel log afterwards and stops the driver at the
# first GPU fault.
R=$REPO
H=$LLAMA_B12973_TREE/migration/b9/drv/b3
B=$R/workspace/scratch/rocm10/b3
# Each driver names its image before sourcing this file: a default once ran a B3 test against B2's libraries.
: "${IMG:?the driver must set IMG}"
LOCK=$R/workspace/gpu.lock
OUT=${OUT:-$B/out}
SUM=$OUT/summary.txt
mkdir -p "$OUT"
export R H B IMG LOCK OUT

imgid() { docker image inspect -f '{{.Id}}' "$1" 2>/dev/null | cut -c8-19; }
# A session on seat0 other than the greeter owns the monitors (the same test as workspace/gpu-step.sh).
desktop_up() {
  local s
  for s in $(loginctl list-sessions --no-legend 2>/dev/null | awk '$2 != 940 && $3 != "greeter" && $4 == "seat0" {print $1}'); do
    case $(loginctl show-session "$s" -p State --value 2>/dev/null) in active|online) return 0;; esac
  done
  return 1
}
# VRAM the desktop holds: everything in use minus what ROCm processes hold (ROCm's free-memory figure misses it).
desktop_mib() {
  local rocm=0 f
  for f in /sys/class/kfd/kfd/proc/*/vram_*; do [ -r "$f" ] && rocm=$(( rocm + $(cat "$f") )); done
  echo $(( ($(cat /sys/class/drm/card1/device/mem_info_vram_used) - rocm) / 1048576 ))
}
export -f imgid desktop_up desktop_mib
vram() { awk '{printf "%d", $1/1048576}' /sys/class/drm/card1/device/mem_info_vram_used; }
faults() {
  journalctl -k --since "$1" --no-pager 2>/dev/null |
    grep -iE 'amdgpu.*(fault|timeout|reset|evict)|ring .* timeout|VM_CONTEXT|trap true|GPU reset|pin failed|Failed to pin'
}
FAILS=0
export NAMEPFX=b3s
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
  docker ps -q --filter name='^b9-' --filter name='^b9-srv$' | xargs -r docker rm -f >/dev/null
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
