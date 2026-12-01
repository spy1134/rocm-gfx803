# Sourced by the B2 drivers. Every command that touches the card runs under the
# shared GPU lock, one step per lock hold, so other jobs on the card get turns.
# step NAME SECS CMD...: runs CMD once (OUT/NAME.done marks it finished), logs to
# OUT/NAME.log, checks the kernel log afterwards and stops the driver at the
# first GPU fault.
R=$REPO
H=$LLAMA_TREE/migration/b2
B=$R/workspace/scratch/rocm10/b2
IMG=${IMG:-b1-ollama:b12734}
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
export NAMEPFX=b2s
step() {
  local name=$1 secs=$2; shift 2
  [ -e "$OUT/$name.done" ] && return 0
  local since t0 rc f st load
  since=$(date '+%F %T'); t0=$(date +%s)
  flock "$LOCK" bash -c 'echo "start $(date +%T) vram $(awk "{printf \"%d\", \$1/1048576}" /sys/class/drm/card1/device/mem_info_vram_used) MiB load $(cut -d" " -f1-3 /proc/loadavg)"; exec timeout "$0" "$@"' "$secs" "$@" > "$OUT/$name.log" 2>&1
  rc=$?
  # timeout stops the docker client, not the container it started.
  docker ps -q --filter name='^b2s-' | xargs -r docker rm -f >/dev/null
  load=$(cut -d' ' -f1-3 /proc/loadavg)
  f=$(faults "$since")
  if [ -n "$f" ]; then
    { echo "FAULT $name rc=$rc ($(( $(date +%s) - t0 )) s): STOPPING"; echo "$f" | tail -8; } | tee -a "$SUM"
    docker ps -q --filter name='^b2s-' | xargs -r docker rm -f >/dev/null
    exit 2
  fi
  if [ $rc = 0 ]; then st=ok; else st=FAILED; FAILS=$((FAILS+1)); fi
  echo "$(date +%T) $st $name rc=$rc $(( $(date +%s) - t0 ))s load_after=$load :: $(grep -av '^\s*$' "$OUT/$name.log" | tail -1 | cut -c1-300)" | tee -a "$SUM"
  [ $st = ok ] && touch "$OUT/$name.done"
  return 0
}
