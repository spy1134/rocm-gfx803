#!/bin/bash
# Patch 149 (per-expert scales stay on the card) with Gemma 4 at Ollama's 64k arguments and start-ollama.sh's fit
# margin (desktop on the card), B1 image against B2: where the fit puts blk.N.ffn_down_exps.scale (load log at
# verbosity 4), and B1's llmbench set (greedy texts must be identical, generation speed). Same for Qwen3.6 35B,
# which has no per-expert scales (greedy texts and speed only).
. "$(dirname "$0")/lib.sh"
export B1H=$LLAMA_TREE/migration/b1
H_SAVE=$H; H=$B1H; . $B1H/bench-lib.sh; H=$H_SAVE
b() {  # label image model args...
  local l=$1; export IMG=$2; shift 2
  echo "vram before $(vram) MiB, load $(cut -d' ' -f1-3 /proc/loadavg), desktop $(pgrep -x plasmashell >/dev/null && echo KDE || echo none)"
  H=$B1H bench "$l" 128 ollama "$@" -lv 4
  echo "load after $(cut -d' ' -f1-3 /proc/loadavg)"
  echo "scale tensors overridden to CPU: $(grep -c 'ffn_down_exps.scale.*overridden' "$OUT/srv-$l.log")"
}
export -f b
step s149-gemma-b1 3600 bash -c 'b g64-b1 b1-ollama:b12734 $GEMMA $GEMMA_ARGS'
step s149-gemma-b2 3600 bash -c 'b g64-b2 b2-ollama:b12734 $GEMMA $GEMMA_ARGS'
step s149-q35-b1 3600 bash -c 'b q35-b1 b1-ollama:b12734 $Q35 $Q35_ARGS'
step s149-q35-b2 3600 bash -c 'b q35-b2 b2-ollama:b12734 $Q35 $Q35_ARGS'
