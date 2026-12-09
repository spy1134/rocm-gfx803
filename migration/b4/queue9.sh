#!/bin/bash
# B4 card queue 9: the steps queues 4 and 7 had not run when the card was stopped. KL divergence of Qwen3.8 27B on
# the image first (correctness, runs at any load); then, once the host is quiet, Qwen3.8 27B dense prompts (B2
# image, B2 + 100, the final set) and the end-to-end bench on the image.
#
# The fit only sees memory held by compute processes, not the desktop's. With a desktop session up, every fit
# target is raised by the desktop's VRAM plus 256 MiB, so the card keeps the same headroom as the headless runs and
# a little more for the desktop's own growth; those steps and their outputs carry "-desk" in the name, because the
# baseline was measured headless.
M=$(dirname "$(readlink -f "$0")")
. "$M/lib.sh"; . "$M/bench-lib.sh"
O=$R/ollama
desktop() { loginctl list-sessions --no-legend 2>/dev/null | awk '$2 != 940 && $3 != "greeter" && $4 == "seat0" {f=1} END {print f ? "up" : "none"}'; }
desk_mib() {
  local rocm=0 f
  for f in /sys/class/kfd/kfd/proc/*/vram_*; do [ -r "$f" ] && rocm=$(( rocm + $(cat "$f") )); done
  echo $(( ($(cat /sys/class/drm/card1/device/mem_info_vram_used) - rocm) / 1048576 ))
}
# extra: MiB to add to a fit target now; sfx: name suffix
setdesk() { if [ "$(desktop)" = up ]; then extra=$(( $(desk_mib) + 256 )); sfx=-desk; else extra=0; sfx=; fi; }

export IMG=b4-ollama:b12734
setdesk
step kld-q38-b4img$sfx 3600 env FITT=$((1400 + extra)) BASE=q38-text "$M/kld.sh" q38-text-gpu-b4img$sfx $Q38 \
  $R/workspace/baseline-6.4.4/llm/texts/kld-text.txt 2 gpu || exit $?

# Speed steps: wait (up to WAITH hours, default 10) for the one-minute load to stay at or below 4 for two minutes.
waitlong() {
  local end=$(( $(date +%s) + ${WAITH:-10} * 3600 )) ok=0
  while [ "$(date +%s)" -lt $end ]; do
    if quiet; then ok=$((ok+1)); [ $ok -ge 8 ] && return 0; else ok=0; fi
    sleep 15
  done
  echo "$(date +%T) NOT RUN $1: host load stayed above 4 for ${WAITH:-10} h" | tee -a "$SUM"; exit 1
}

waitlong m-q38; setdesk
IMG=b2-ollama:b12734 SECS=5400 WAITQ=0 "$M/multi.sh" q38$sfx "b2img 100only full2" \
  "./llama-bench -fa 1 -ctk q8_0 -ctv q8_0 -n 0 -r 2 -o md -m $O/$Q38 -fitt $((1024 + extra)) -p 512,2048 -b 2048 -ub 512" || exit $?

for x in "gemma 256 ollama $GEMMA $GEMMA_ARGS" "q35 256 ollama $Q35 $Q35_ARGS" \
         "q38plain 200 1024 $Q38 $Q38_ARGS" "q38mtp1 200 1024 $Q38 $Q38_ARGS -md $MTP --spec-type draft-mtp --spec-draft-n-max 1"; do
  set -- $x; waitlong bench-$1; setdesk
  name=$1-b4$sfx n=$2 ft=$3; shift 3
  # start-ollama.sh's margin already counts the desktop's VRAM.
  if [ "$ft" = ollama ]; then
    ft=$(ollama_fitt); [ -n "$sfx" ] && ft=$(( ft + 256 ))
  else
    ft=$(( ft + extra ))
  fi
  step "bench-$name" 7200 bash -c 'echo "desktop: ${1:-none}"; echo "load before $(cut -d" " -f1-3 /proc/loadavg)"; shift; bench "$@"; rc=$?; echo "load after $(cut -d" " -f1-3 /proc/loadavg)"; exit $rc' \
    _ "$sfx" "$name" "$n" "$ft" "$@" || exit $?
done
echo "QUEUE9 DONE"
