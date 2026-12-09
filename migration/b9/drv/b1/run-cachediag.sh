#!/bin/bash
# run-cachediag.sh: where the memory goes with and without upstream's MoE cache, and the cache's hit rate. One
# llama-server start per case at log verbosity 4 (as Ollama starts it), the warm-up and the six greedy prompts of
# prompts.json, then a clean stop so the cache prints its statistics. Cases: Gemma 4 and Qwen3.6 35B, cache off
# (the section-6 setup) and cache on (share 0, the fit target raised by the cache size).
. $LLAMA_B12973_TREE/migration/b9/drv/b1/lib.sh
. $LLAMA_B12973_TREE/migration/b9/drv/b1/bench-lib.sh
diag() {  # LABEL EXTRA_MIB MODEL ARGS...: fit target = start-ollama.sh margin + EXTRA_MIB, read under the lock
  local l=$1 ex=$2 m=$3; shift 3
  export FITT=$(( $(ollama_fitt) + ex )); echo "fit target: $FITT"
  "$H/srv.sh" "$l" "$m" -lv 4 "$@" || return 1
  python3 - "$l" <<'EOF'
import json, sys, urllib.request, pathlib
P = json.load(open("$LLAMA_B12973_TREE/migration/b9/drv/b1/prompts.json"))
for p in [{"id": "warmup", "text": P["warmup"]}] + P["greedy"]:
    body = {"messages": [{"role": "user", "content": p["text"]}], "temperature": 0, "top_k": 1, "seed": 1,
            "max_tokens": 256, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
    r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8091/v1/chat/completions",
        json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=3600))
    t = r["timings"]
    print(f"{sys.argv[1]} {p['id']:8s} gen {t['predicted_n']:4d} @ {t['predicted_per_second']:6.2f} tok/s", flush=True)
EOF
  echo "loaded: VRAM $(vram) MiB"
  docker stop -t 120 b1srv >/dev/null
  docker logs b1srv > "$OUT/srv-$l.log" 2>&1; docker rm -f b1srv >/dev/null
  grep -aE 'moe_cache|MoE cache|MoE experts|layers, |fit|model buffer size|KV buffer size|compute buffer size|offloaded|override' "$OUT/srv-$l.log" | cut -c1-220 | tail -40
}
export -f diag
# shellcheck disable=SC2086
step diag-gemma-off 3600 bash -c 'diag "$@"' _ diag-gemma-off 0 $GEMMA $GEMMA_ARGS
step diag-gemma-cache 3600 bash -c 'diag "$@"' _ diag-gemma-cache 3524 $GEMMA $GEMMA_ARGS --moe-cache-mib 3524
step diag-q35-off 3600 bash -c 'diag "$@"' _ diag-q35-off 0 $Q35 $Q35_ARGS
step diag-q35-cache 3600 bash -c 'diag "$@"' _ diag-q35-cache 4452 $Q35 $Q35_ARGS --moe-cache-mib 4452
echo "DIAG DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
