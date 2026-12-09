#!/bin/bash
# run-vram.sh: where the VRAM beyond the fit's plan goes. One server per case with the HIP pool trace on (B3_POOL_TRACE,
# a measurement-only log line per new pool buffer) and log verbosity 4 (the fit's plan, the buffer sizes); vram.py
# samples the card's VRAM after load and after each request. No speed figures, so no load gate.
export IMG=b2-ollama:b12734  # the scratch build's binaries are mounted over the image's /opt/b1/bin
. $LLAMA_B12973_TREE/migration/b9/drv/b3/lib.sh
. $LLAMA_B12973_TREE/migration/b9/drv/b3/bench-lib.sh
export BIN=${BIN:-$B/bin}
vr() {  # LABEL MODEL ARGS...
  local l=$1 m=$2; shift 2
  export FITT=$(ollama_fitt); echo "fit target: $FITT"
  EXTRA_ENV="-e B3_POOL_TRACE=1 ${VENV:-}" "$H/srv.sh" "$l" "$m" -lv 4 "$@" || return 1
  python3 "$H/vram.py" "$l" "$OUT/vram.txt"; local rc=$?
  "$H/srv.sh" --stop "$l"
  grep -aE 'projected to use|MiB free|model buffer size|KV buffer size|compute buffer size|MoE cache|B3 pool' "$OUT/srv-$l.log" | cut -c1-200 | tail -40
  return $rc
}
export -f vr
[ "${1:-}" = --functions-only ] && return 0
# shellcheck disable=SC2086
{
step vr-g-fit   2400 bash -c 'vr "$@"' _ vr-g-fit $GEMMA $GEMMA_ARGS
step vr-q-fit   2400 bash -c 'vr "$@"' _ vr-q-fit $Q35 $Q35_ARGS
step vr-g-list  2400 bash -c 'vr "$@"' _ vr-g-list $GEMMA $GEMMA_ARGS --moe-cache-cpu-share 1 --moe-cache-list $HOT
step vr-q-list  2400 bash -c 'vr "$@"' _ vr-q-list $Q35 $Q35_ARGS --moe-cache-cpu-share 1 --moe-cache-list $HOT
}
echo "VRAM DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
