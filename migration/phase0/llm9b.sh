#!/bin/bash
# llm9b.sh [OUT]: the dense-model part of the LLM baseline with the shipped Ollama image (rocm-gfx803-ollama:latest),
# for Qwen3.5 9B Heretic Q4_K_M (ollama/import/qwen3.5-9b-heretic-ara), which replaces Qwen3.8 27B as the dense gate
# model: it runs entirely on the card, so its generation speed measures the GPU kernels rather than host RAM.
#   1. KL divergence against CPU reference logits on plain text (2 x 2048): default batch, and -ub 2 (the MTP verify
#      batch shape).
#   2. Greedy text and speed (llmbench.py) through the image's llama-server: plain twice, then with the model's own
#      MTP head drafting one token.
# Same OUT, step markers and fault handling as llm.sh; run it under workspace/gpu-step.sh.
set -u
R=$REPO; H=$(cd "$(dirname "$0")" && pwd)
OUT=$(realpath -m "${1:-$R/workspace/baseline-6.4.4/llm}"); mkdir -p "$OUT" "$OUT/texts"; SUM=$OUT/summary.txt
export OUT
IMG=rocm-gfx803-ollama:latest
Q9D=qwen3.5-9b-heretic-ara; Q9F=Qwen3.5-9B-Heretic-Q4_K_M.gguf; Q9=import/$Q9D/$Q9F
cp -n $R/workspace/scratch/moecache-1112/results/kld-text.txt $OUT/texts/
vram() { awk '{printf "%d", $1/1048576}' /sys/class/drm/card1/device/mem_info_vram_used; }
faults() { journalctl -k --since "$1" --no-pager 2>/dev/null | grep -iE 'amdgpu.*(fault|timeout|reset)|ring .* timeout|VM_CONTEXT|trap true|GPU reset|pin failed' ; }
cleanup() { docker rm -f q38srv >/dev/null 2>&1; }
step() {
  local name=$1 secs=$2; shift 2
  [ -e "$OUT/$name.done" ] && return 0
  local since t0 v0 rc f st
  since=$(date '+%F %T'); t0=$(date +%s); v0=$(vram)
  timeout "$secs" "$@" > "$OUT/$name.log" 2>&1; rc=$?
  f=$(faults "$since")
  if [ -n "$f" ]; then
    cleanup; { echo "FAULT $name rc=$rc ($(( $(date +%s) - t0 )) s): STOPPING"; echo "$f" | tail -5; } | tee -a "$SUM"; exit 2
  fi
  [ $rc = 0 ] && st=ok || st=FAILED
  echo "$(date +%T) $st $name rc=$rc $(( $(date +%s) - t0 ))s vram_before=${v0}MiB :: $(grep -av '^\s*$' "$OUT/$name.log" | tail -1 | cut -c1-400)" | tee -a "$SUM"
  [ $st = ok ] && touch "$OUT/$name.done"
}
echo "llm9b.sh image $IMG id $(docker images -q $IMG) started $(date -Is)" >> "$SUM"
cleanup

K=$H/kld.sh
step kld-q9-base 3600 $K q9-text $Q9 $OUT/texts/kld-text.txt 2 base
step kld-q9-gpu 3600 $K q9-text-gpu $Q9 $OUT/texts/kld-text.txt 2 gpu
step kld-q9-gpu-ub2 3600 $K q9-text-gpu-ub2 $Q9 $OUT/texts/kld-text.txt 2 gpu -ub 2

q9_run() {  # LABEL [extra server args]: the image's llama-server with the 9B, one llmbench pass, stop.
  local l=$1; shift
  MDIR=$Q9D MODEL=$Q9F XARGS="$*" $R/workspace/scratch/q38/srv.sh $OUT/run-$l || { cleanup; return 1; }
  python3 $H/llmbench.py server q9 "$l" $OUT/bench 200; local rc=$?
  echo "loaded: VRAM $(vram) MiB"
  docker logs q38srv 2>&1 | grep -E 'model buffer size|KV buffer size|compute buffer size|offloaded|draft acceptance|mtp|MTP' | tail -10
  cleanup; return $rc
}
export R H OUT Q9D Q9F; export -f vram cleanup q9_run
step bench-q9-plain-1 3600 bash -c 'q9_run "$@"' _ q9-plain-1
step bench-q9-plain-2 3600 bash -c 'q9_run "$@"' _ q9-plain-2
step bench-q9-mtp1 3600 bash -c 'q9_run "$@"' _ q9-mtp1 --spec-type draft-mtp --spec-draft-n-max 1
echo "LLM9B DONE $(date +%T)" | tee -a "$SUM"
