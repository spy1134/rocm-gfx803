#!/bin/bash
# B4 card queue 11: repeats of two queue 9 steps. The Qwen3.8 27B dense-prompt comparison (B2 image, B2 + 100,
# final set) again, because its first round overlapped heavy disk I/O on the host; and the end-to-end bench of
# Qwen3.8 27B with the MTP drafter at a fit target of 1536 MiB, because at 1024 MiB the server ran out of VRAM on
# the first 2k-token prompt (the fp32 prompt GEMM's pool scratch is not in the fit's plan, and the drafter's
# context keeps a pool of its own). Quiet host only (load <= 4), headless names; a desktop session is reported.
M=$(dirname "$(readlink -f "$0")")
. "$M/lib.sh"; . "$M/bench-lib.sh"
O=$R/ollama
waitlong() {
  local end=$(( $(date +%s) + ${WAITH:-10} * 3600 )) ok=0
  while [ "$(date +%s)" -lt $end ]; do
    if quiet; then ok=$((ok+1)); [ $ok -ge 8 ] && return 0; else ok=0; fi
    sleep 15
  done
  echo "$(date +%T) NOT RUN $1: host load stayed above 4 for ${WAITH:-10} h" | tee -a "$SUM"; exit 1
}
desktop() { loginctl list-sessions --no-legend 2>/dev/null | awk '$2 != 940 && $3 != "greeter" && $4 == "seat0" {f=1} END {print f ? "up" : "none"}'; }
export IMG=b4-ollama:b12734

waitlong m-q38-r2
[ "$(desktop)" = up ] && { echo "$(date +%T) NOT RUN m-q38-r2: desktop session up" | tee -a "$SUM"; exit 1; }
IMG=b2-ollama:b12734 ROUND=2 SECS=5400 WAITQ=0 "$M/multi.sh" q38 "b2img 100only full2" \
  "./llama-bench -fa 1 -ctk q8_0 -ctv q8_0 -n 0 -r 2 -o md -m $O/$Q38 -fitt 1024 -p 512,2048 -b 2048 -ub 512" || exit $?

waitlong bench-q38mtp1f1536-b4
[ "$(desktop)" = up ] && { echo "$(date +%T) NOT RUN bench-q38mtp1f1536-b4: desktop session up" | tee -a "$SUM"; exit 1; }
step bench-q38mtp1f1536-b4 7200 bash -c 'echo "desktop: none"; echo "load before $(cut -d" " -f1-3 /proc/loadavg)"; bench "$@"; rc=$?; echo "load after $(cut -d" " -f1-3 /proc/loadavg)"; exit $rc' \
  _ q38mtp1f1536-b4 200 1536 $Q38 $Q38_ARGS -md $MTP --spec-type draft-mtp --spec-draft-n-max 1 || exit $?
echo "QUEUE11 DONE"
