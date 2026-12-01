# Sourced by the B3 drivers after lib.sh: B1's models and Ollama 0.40.19's llama-server arguments for their tags
# (migration/b1/bench-lib.sh), and bench LABEL NPRED MODEL ARGS...: one server start from the B3 build (srv.sh),
# one llmbench pass, a clean stop with the log in OUT/srv-LABEL.log. Fit target: start-ollama.sh's margin.
. $LLAMA_TREE/migration/b1/bench-lib.sh
HOT=/moe-hot
bench3() {
  local l=$1 n=$2 m=$3; shift 3
  export FITT=$(ollama_fitt); echo "fit target: $FITT  load at start: $(cut -d' ' -f1-3 /proc/loadavg)"
  "$H/srv.sh" "$l" "$m" -lv 4 "$@" || return 1
  python3 "$H/../b1/llmbench.py" server x "$l" "$OUT/bench" "$n"; local rc=$?
  echo "loaded: VRAM $(vram) MiB  load at end: $(cut -d' ' -f1-3 /proc/loadavg)"
  "$H/srv.sh" --stop "$l"
  grep -aE 'moe_cache|MoE cache|listed experts|model buffer size|KV buffer size|compute buffer size|offloaded|MiB free|fitting|projected' "$OUT/srv-$l.log" | cut -c1-220 | tail -24
  return $rc
}
export HOT
export -f bench3
