# Sourced by the B3 drivers after lib.sh: B1's models and Ollama 0.40.19's llama-server arguments for their tags
# (migration/b1/bench-lib.sh), and bench LABEL NPRED MODEL ARGS...: one server start from the B3 build (srv.sh),
# one llmbench pass, a clean stop with the log in OUT/srv-LABEL.log. Fit target: start-ollama.sh's margin.
. $LLAMA_TREE/migration/b1/bench-lib.sh
HOT=/moe-hot
bench3() {
  local l=$1 n=$2 m=$3; shift 3
  export FITT=$(( $(ollama_fitt) + ${FITT_EXTRA:-0} )); echo "fit target: $FITT  load at start: $(cut -d' ' -f1-3 /proc/loadavg)"
  # a speed run counts only below load 4. The one-minute average still carries the previous card job's CPU work for a
  # few minutes, so wait up to 5 minutes for it to decay before giving the card back
  local t
  for t in $(seq 30); do awk '{exit !($1 > 4)}' /proc/loadavg || break; sleep 10; done
  echo "load before the server: $(cut -d' ' -f1-3 /proc/loadavg)"
  if awk '{exit !($1 > 4)}' /proc/loadavg; then echo "CONTENDED at start"; return 3; fi
  "$H/srv.sh" "$l" "$m" -lv 4 "$@" || return 1
  rm -f "${OUT:?}/cpu-${l:?}.txt"; "$H/cpusample.sh" "$OUT/cpu-$l.txt" & local sp=$!
  python3 "$H/llmbench.py" server x "$l" "$OUT/bench" "$n"; local rc=$?
  kill $sp
  echo "loaded: VRAM $(vram) MiB  load at end: $(cut -d' ' -f1-3 /proc/loadavg)"
  "$H/srv.sh" --stop "$l"
  # the one-minute average at the end still holds the server's own threads: read it after a minute of cool-down, and
  # judge the run by the CPU other processes used while it ran
  sleep 60
  local foreign; foreign=$(awk '{s+=$1; if ($1>m) m=$1; n++} END {printf "mean %.2f max %.2f cores over %d samples", s/n, m, n}' "$OUT/cpu-$l.txt")
  echo "load after cool-down: $(cut -d' ' -f1-3 /proc/loadavg); other processes' CPU during the run: $foreign"
  awk '{exit !($1 > 4)}' /proc/loadavg && echo "CONTENDED at end"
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
    if grep -q 'CONTENDED at end' "$OUT/$name.log"; then
      cp "$OUT/$name.log" "$OUT/$name.contended-$i.log"; rm -f "${OUT:?}/${name:?}.done"
    elif ! grep -q 'CONTENDED at start' "$OUT/$name.log"; then
      return 0
    fi
    echo "$(date +%T) retry $name (contended)" >> "$SUM"
    sleep 300
  done
}
export -f qstep
