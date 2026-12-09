# Sourced by the B3 drivers after lib.sh: B1's models and Ollama 0.40.19's llama-server arguments for their tags
# (migration/b1/bench-lib.sh), and bench LABEL NPRED MODEL ARGS...: one server start from the B3 build (srv.sh),
# one llmbench pass, a clean stop with the log in OUT/srv-LABEL.log. Fit target: start-ollama.sh's margin (plus
# FITT_EXTRA), or llama-server's default with FITT_NONE=1.
. $LLAMA_B12973_TREE/migration/b9/drv/b1/bench-lib.sh
HOT=/moe-hot
bench3() {
  local l=$1 n=$2 m=$3; shift 3
  if [ "${FITT_NONE:-0}" = 1 ]; then
    unset FITT; echo "fit target: llama-server's default  load at start: $(cut -d' ' -f1-3 /proc/loadavg)"
  else
    export FITT=$(( $(ollama_fitt) + ${FITT_EXTRA:-0} )); echo "fit target: $FITT  load at start: $(cut -d' ' -f1-3 /proc/loadavg)"
  fi
  # a speed run counts only below load 4. The one-minute average still carries the previous card job's CPU work for a
  # few minutes, so wait up to 5 minutes for it to decay before giving the card back
  local t
  for t in $(seq 30); do awk '{exit !($1 > 4)}' /proc/loadavg || break; sleep 10; done
  echo "load before the server: $(cut -d' ' -f1-3 /proc/loadavg)"
  # BENCH_ALLOW_CONTENDED=1: the caller has waited long enough and takes the run with the mark instead
  if awk '{exit !($1 > 4)}' /proc/loadavg; then echo "CONTENDED at start"; [ "${BENCH_ALLOW_CONTENDED:-0}" = 1 ] || return 3; fi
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

qstep() {  # NAME SECS CMD...: a speed step, retried while the bench reports contention
  # It takes the card only when the one-minute load is at most 4 and no desktop session is up (SPEED_HEADLESS=0 drops
  # the second condition): the waiting happens here, outside gpu-step.sh's lock, so other jobs keep their turns.
  # The fixed cache budgets fill the card as far as the headless baseline did, and the baseline's speed figures are
  # headless, so a desktop session that appears during the step ends the server at once and the run is discarded.
  local name=$1 i
  for i in $(seq 30); do
    [ -e "$OUT/$name.done" ] && return 0
    until awk '{exit !($1 <= 4)}' /proc/loadavg && { [ "${SPEED_HEADLESS:-1}" = 0 ] || ! desktop_up; }; do sleep 60; done
    rm -f "$OUT/$name.desktop"
    if [ "${SPEED_HEADLESS:-1}" = 1 ]; then
      ( while sleep 2; do
          if desktop_up; then docker kill b9-srv >/dev/null 2>&1; date +%T > "$OUT/$name.desktop"; break; fi
        done ) & QW=$!
      trap '[ -n "${QW:-}" ] && kill "$QW" 2>/dev/null' EXIT
    fi
    step "$@"
    [ -n "${QW:-}" ] && { kill "$QW" 2>/dev/null; wait "$QW" 2>/dev/null; QW=; }
    if [ -e "$OUT/$name.desktop" ]; then
      echo "$(date +%T) DISCARDED $name: a desktop session appeared at $(cat "$OUT/$name.desktop"), server killed" >> "$SUM"
      mv "$OUT/$name.log" "$OUT/$name.desktop-$i.log"; rm -f "${OUT:?}/${name:?}.done" "$OUT/$name.desktop"
      continue
    fi
    if grep -q 'CONTENDED at end' "$OUT/$name.log"; then
      cp "$OUT/$name.log" "$OUT/$name.contended-$i.log"; rm -f "${OUT:?}/${name:?}.done"
    elif [ -e "$OUT/$name.done" ] || ! grep -q 'CONTENDED at start' "$OUT/$name.log"; then
      return 0
    fi
    echo "$(date +%T) retry $name (contended)" >> "$SUM"
    sleep 300
  done
}
export -f qstep
