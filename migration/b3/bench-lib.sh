# Sourced by the B3 drivers after lib.sh: B1's models and Ollama 0.40.19's llama-server arguments for their tags
# (migration/b1/bench-lib.sh), and bench LABEL NPRED MODEL ARGS...: one server start from the B3 build (srv.sh),
# one llmbench pass, a clean stop with the log in OUT/srv-LABEL.log. Fit target: start-ollama.sh's margin.
. $LLAMA_TREE/migration/b1/bench-lib.sh
HOT=/moe-hot
bench3() {
  local l=$1 n=$2 m=$3; shift 3
  export FITT=$(ollama_fitt); echo "fit target: $FITT  load at start: $(cut -d' ' -f1-3 /proc/loadavg)"
  # a speed run counts only below load 4. The one-minute average still carries the previous card job's CPU work for a
  # few minutes, so wait up to 5 minutes for it to decay before giving the card back
  local t
  for t in $(seq 30); do awk '{exit !($1 > 4)}' /proc/loadavg || break; sleep 10; done
  echo "load before the server: $(cut -d' ' -f1-3 /proc/loadavg)"
  if awk '{exit !($1 > 4)}' /proc/loadavg; then echo "CONTENDED at start"; return 3; fi
  "$H/srv.sh" "$l" "$m" -lv 4 "$@" || return 1
  python3 "$H/llmbench.py" server x "$l" "$OUT/bench" "$n"; local rc=$?
  echo "loaded: VRAM $(vram) MiB  load at end: $(cut -d' ' -f1-3 /proc/loadavg)"
  awk '{exit !($1 > 4)}' /proc/loadavg && echo "CONTENDED at end"
  "$H/srv.sh" --stop "$l"
  grep -aE 'moe_cache|MoE cache|listed experts|model buffer size|KV buffer size|compute buffer size|offloaded|MiB free|fitting|projected' "$OUT/srv-$l.log" | cut -c1-220 | tail -24
  return $rc
}
export HOT
export -f bench3

qstep() {  # NAME SECS CMD...: step, retried while the bench reports contention (bench3 waits for the load inside)
  local name=$1 i
  for i in $(seq 30); do
    [ -e "$OUT/$name.done" ] && return 0
    step "$@"
    [ -e "$OUT/$name.done" ] && return 0
    grep -q 'CONTENDED at start' "$OUT/$name.log" || return 0
    echo "$(date +%T) retry $name (contended)" >> "$SUM"
    sleep 300
  done
}
export -f qstep
