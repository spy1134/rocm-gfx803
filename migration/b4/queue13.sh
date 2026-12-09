#!/bin/bash
# B4 card queue 13: quiet repeats of three steps (Qwen3.8 27B: dense prompts B2 / B2 + 100 / final set, the
# end-to-end bench with the MTP drafter at fit target 1536 MiB, the plain end-to-end bench). The host load is checked
# again once the card lock is held, because the lock can be busy for hours while the load changes: a step whose
# load is above 4 when it gets the card gives the lock back at once (rc 99, logged as FAILED, no .done) and is tried
# again after the next quiet stretch, up to TRIES times. Headless only.
M=$(dirname "$(readlink -f "$0")")
. "$M/lib.sh"; . "$M/bench-lib.sh"
O=$R/ollama
export IMG=b4-ollama:b12734
desktop() { loginctl list-sessions --no-legend 2>/dev/null | awk '$2 != 940 && $3 != "greeter" && $4 == "seat0" {f=1} END {print f ? "up" : "none"}'; }
waitlong() {
  local end=$(( $(date +%s) + ${WAITH:-10} * 3600 )) ok=0
  while [ "$(date +%s)" -lt $end ]; do
    if quiet && [ "$(desktop)" = none ]; then ok=$((ok+1)); [ $ok -ge 8 ] && return 0; else ok=0; fi
    sleep 15
  done
  echo "$(date +%T) NOT RUN $1: host not quiet and headless for ${WAITH:-10} h" | tee -a "$SUM"; exit 1
}
# Inside the lock: wait up to 5 min for load <= 4, else give the card back.
QC='t=0; while ! awk -v l="$(cut -d" " -f1 /proc/loadavg)" "BEGIN{exit !(l<=4.0)}"; do [ $t -ge 300 ] && { echo "load $(cut -d" " -f1-3 /proc/loadavg) above 4 with the lock held: not run"; exit 99; }; sleep 15; t=$((t+15)); done'
export QC
retry() {  # NAME CMD...: step NAME until it has a .done, at most TRIES quiet attempts
  local name=$1 i; shift
  for i in $(seq "${TRIES:-12}"); do
    [ -e "$OUT/$name.done" ] && return 0
    waitlong "$name"
    step "$name" "$@"
  done
  [ -e "$OUT/$name.done" ] || { echo "$(date +%T) NOT RUN $name: no quiet slot in ${TRIES:-12} tries" | tee -a "$SUM"; exit 1; }
}
retry m-q38-r2 5400 bash -c "$QC"'; docker run --rm --name b4s-m-q38 '"$GFX803_ARGS_STR"' -v '"$R/ollama:$R/ollama:ro"' -v '"$B/libs:/libs:ro"' -v '"$B/multi-q38.sh:/multi.sh:ro"' --entrypoint bash b2-ollama:b12734 /multi.sh' || exit $?
B1='eval "$QC"; echo "desktop: none"; echo "load before $(cut -d" " -f1-3 /proc/loadavg)"; bench "$@"; rc=$?; echo "load after $(cut -d" " -f1-3 /proc/loadavg)"; exit $rc'
retry bench-q38mtp1f1536-b4 7200 bash -c "$B1" _ q38mtp1f1536-b4 200 1536 $Q38 $Q38_ARGS -md $MTP --spec-type draft-mtp --spec-draft-n-max 1 || exit $?
retry bench-q38plain-b4-r2 7200 bash -c "$B1" _ q38plain-b4-r2 200 1024 $Q38 $Q38_ARGS || exit $?
echo "QUEUE13 DONE"
