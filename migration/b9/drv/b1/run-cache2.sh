#!/bin/bash
# run-cache2.sh: upstream's MoE cache in the layout it is made for. Raising llama-server's fit target by the cache
# size (run-check.sh) makes the fit move whole layers, attention included, to the CPU, and the cache then covers only
# the few layers whose experts alone are in host memory. Here every layer stays on the card and every expert in host
# memory (-cmoe); the cache takes the VRAM the experts would have had (the baseline's hot budgets) and the fit target
# stays start-ollama.sh's margin. Speed (llmbench.py, log verbosity 4, clean stop so the cache prints its hit rate),
# with CPU shares 0 and 0.5, a -cmoe run without cache as the floor, and KL divergence at a one-token batch.
. $LLAMA_B12973_TREE/migration/b9/drv/b1/lib.sh
. $LLAMA_B12973_TREE/migration/b9/drv/b1/bench-lib.sh
K=$H/kld.sh
T=$R/workspace/baseline-6.4.4/llm/texts
bench2() {  # LABEL NPRED MODEL ARGS...
  local l=$1 n=$2 m=$3; shift 3
  export FITT=$(ollama_fitt); echo "fit target: $FITT"
  "$H/srv.sh" "$l" "$m" -lv 4 "$@" || return 1
  python3 "$H/llmbench.py" server x "$l" "$OUT/bench" "$n"; local rc=$?
  echo "loaded: VRAM $(vram) MiB"
  docker stop -t 120 b1srv >/dev/null
  docker logs b1srv > "$OUT/srv-$l.log" 2>&1; docker rm -f b1srv >/dev/null
  grep -aE 'moe_cache|MoE cache|layers, |offloaded|model buffer size|KV buffer size|compute buffer size|MiB free' "$OUT/srv-$l.log" | cut -c1-220 | tail -20
  return $rc
}
export -f bench2
# shellcheck disable=SC2086
step c2-gemma-cmoe 3600 bash -c 'bench2 "$@"' _ c2-gemma-cmoe 256 $GEMMA $GEMMA_ARGS -cmoe
step c2-gemma-cmoe-cache-s0 3600 bash -c 'bench2 "$@"' _ c2-gemma-cmoe-cache-s0 256 $GEMMA $GEMMA_ARGS -cmoe --moe-cache-mib 3524 --moe-cache-cpu-share 0
step c2-gemma-cmoe-cache-s05 3600 bash -c 'bench2 "$@"' _ c2-gemma-cmoe-cache-s05 256 $GEMMA $GEMMA_ARGS -cmoe --moe-cache-mib 3524 --moe-cache-cpu-share 0.5
step c2-q35-cmoe 3600 bash -c 'bench2 "$@"' _ c2-q35-cmoe 256 $Q35 $Q35_ARGS -cmoe
step c2-q35-cmoe-cache-s0 3600 bash -c 'bench2 "$@"' _ c2-q35-cmoe-cache-s0 256 $Q35 $Q35_ARGS -cmoe --moe-cache-mib 4452 --moe-cache-cpu-share 0
step c2-q35-cmoe-cache-s05 3600 bash -c 'bench2 "$@"' _ c2-q35-cmoe-cache-s05 256 $Q35 $Q35_ARGS -cmoe --moe-cache-mib 4452 --moe-cache-cpu-share 0.5
step kld-gemma-gpu-ub1-cmoe-cache 3600 env FITT=2200 $K gemma-chat-gpu-ub1-cmoe-cache $GEMMA $T/chat-text.txt 6 gpu -b 2048 -ub 1 -cmoe --moe-cache-mib 3524
step kld-q35-gpu-ub1-cmoe-cache 3600 $K q35-text-gpu-ub1-cmoe-cache $Q35 $T/kld-text.txt 2 gpu -b 2048 -ub 1 -cmoe --moe-cache-mib 4452
echo "CACHE2 DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
