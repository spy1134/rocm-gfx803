#!/bin/bash
# llm.sh [OUT]: the LLM part of the baseline with the shipped Ollama image (rocm-gfx803-ollama:latest), one GPU job at a
# time, kernel log checked after each step, stops at the first GPU fault; finished steps leave OUT/<step>.done.
#   1. test-backend-ops over every op on ROCm0 against the CPU, with the image's libggml (KBIN).
#   2. KL divergence against fresh CPU reference logits: Gemma 4 26B on chat-format text (6 x 2048 tokens), Qwen3.6
#      35B and Qwen3.8 27B on plain text (2 x 2048); one-token decode (-ub 1) with and without the hot list where the
#      model has one, and the default batch (prompt path).
#   3. Greedy text and speed (llmbench.py): Gemma 4 64k and Qwen3.6 35B 32k through Ollama with the hot lists in
#      ollama/moe-hot (start-ollama.sh defaults), two loads each; Qwen3.8 27B through the image's llama-server, plain
#      and with its MTP head (one drafted token).
set -u
R=$REPO; H=$(cd "$(dirname "$0")" && pwd)
OUT=$(realpath -m "${1:-$R/workspace/baseline-6.4.4/llm}"); mkdir -p "$OUT"; SUM=$OUT/summary.txt
export OUT
IMG=rocm-gfx803-ollama:latest
GEMMA=models/blobs/sha256-69d2613cfed771fb678b6abb6e4cb818cd374e805a9bc90b70a9619b8845c527
Q35=models/blobs/sha256-ae2fb73ac0da875640269f1e65e9c7fb415b066c6d544c3eef9adb0d03f04792
Q38=import/qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_M.gguf
GHOT=$R/ollama/moe-hot/sha256-69d2613cfed771fb678b6abb6e4cb818cd374e805a9bc90b70a9619b8845c527.hot
QHOT=$R/ollama/moe-hot/sha256-ae2fb73ac0da875640269f1e65e9c7fb415b066c6d544c3eef9adb0d03f04792.hot
mkdir -p $OUT/texts; cp -n $R/workspace/scratch/k-1123/chat-text.txt $R/workspace/scratch/moecache-1112/results/kld-text.txt $OUT/texts/
vram() { awk '{printf "%d", $1/1048576}' /sys/class/drm/card1/device/mem_info_vram_used; }
faults() { journalctl -k --since "$1" --no-pager 2>/dev/null | grep -iE 'amdgpu.*(fault|timeout|reset)|ring .* timeout|VM_CONTEXT|trap true|GPU reset|pin failed' ; }
cleanup() { docker rm -f q38srv >/dev/null 2>&1; [ "$(docker inspect -f '{{.State.Running}}' ollama 2>/dev/null)" = true ] && $R/start-ollama.sh --stop; }
FAILS=0
step() {
  local name=$1 secs=$2; shift 2
  [ -e "$OUT/$name.done" ] && return 0
  local since t0 v0 rc f
  since=$(date '+%F %T'); t0=$(date +%s); v0=$(vram)
  timeout "$secs" "$@" > "$OUT/$name.log" 2>&1; rc=$?
  f=$(faults "$since")
  if [ -n "$f" ]; then
    cleanup; { echo "FAULT $name rc=$rc ($(( $(date +%s) - t0 )) s): STOPPING"; echo "$f" | tail -5; } | tee -a "$SUM"; exit 2
  fi
  local tb ig st
  tb=$(grep -ac 'Traceback (most recent call last)' "$OUT/$name.log"); ig=$(grep -ac '^Exception ignored in' "$OUT/$name.log")
  # A traceback printed by "Exception ignored in" comes from a destructor at interpreter exit, after the work is done.
  if [ $rc = 0 ] && [ "$tb" -le "$ig" ]; then st=ok
  elif [[ " ${EXPECT_FAIL:-} " == *" $name "* ]] && [ $rc != 0 ]; then st=EXPECTED-FAIL
  else st=FAILED; FAILS=$((FAILS+1)); fi
  echo "$(date +%T) $st $name rc=$rc $(( $(date +%s) - t0 ))s vram_before=${v0}MiB :: $(grep -av '^\s*$' "$OUT/$name.log" | tail -1 | cut -c1-400)" | tee -a "$SUM"
  [ $st != FAILED ] && touch "$OUT/$name.done"
}
[ -s "$SUM" ] || echo "image $IMG id $(docker images -q $IMG) started $(date -Is)" > "$SUM"
cleanup

# 1. test-backend-ops: the binary is placed beside the image's libraries, so its backend loader finds them there.
. $R/container-args.sh; gfx803_gpu_args
step tbo 10800 docker run --rm "${GFX803_ARGS[@]}" -e LD_LIBRARY_PATH=$OUT/kbin -v $OUT/kbin:$OUT/kbin:ro -w $OUT/kbin \
  --entrypoint $OUT/kbin/test-backend-ops $IMG test -b ROCm0

# 2. KL divergence.
K=$H/kld.sh
step kld-gemma-base 7200 $K gemma-chat $GEMMA $OUT/texts/chat-text.txt 6 base
step kld-gemma-gpu-ub1 7200 env FITT=2200 $K gemma-chat-gpu-ub1 $GEMMA $OUT/texts/chat-text.txt 6 gpu -b 2048 -ub 1
step kld-gemma-gpu-ub1-hot 7200 env FITT=2200 $K gemma-chat-gpu-ub1-hot $GEMMA $OUT/texts/chat-text.txt 6 gpu -b 2048 -ub 1 --moe-hot $GHOT
step kld-gemma-gpu 7200 env FITT=2200 $K gemma-chat-gpu $GEMMA $OUT/texts/chat-text.txt 6 gpu
step kld-q35-base 7200 $K q35-text $Q35 $OUT/texts/kld-text.txt 2 base
step kld-q35-gpu 7200 $K q35-text-gpu $Q35 $OUT/texts/kld-text.txt 2 gpu
step kld-q35-gpu-ub1-hot 7200 $K q35-text-gpu-ub1-hot $Q35 $OUT/texts/kld-text.txt 2 gpu -b 2048 -ub 1 --moe-hot $QHOT
step kld-q38-base 7200 $K q38-text $Q38 $OUT/texts/kld-text.txt 2 base
step kld-q38-gpu 7200 $K q38-text-gpu $Q38 $OUT/texts/kld-text.txt 2 gpu
step kld-q38-gpu-ub2 7200 $K q38-text-gpu-ub2 $Q38 $OUT/texts/kld-text.txt 2 gpu -ub 2

# 3. Greedy text and speed.
ollama_run() {  # TAG LABEL: one Ollama start, one llmbench pass, the runner's load lines, stop.
  $R/start-ollama.sh >/dev/null || return 1
  for i in $(seq 120); do curl -sf http://127.0.0.1:11434/api/version >/dev/null && break; sleep 1; done
  sleep 5
  docker logs ollama 2>&1 | grep -m1 'inference compute' || true
  docker logs ollama 2>&1 | grep -q 'inference compute.*library=ROCm' || { echo "Ollama did not find the card"; cleanup; return 1; }
  python3 $H/llmbench.py ollama "$1" "$2" $OUT/bench; rc=$?
  echo "loaded: VRAM $(vram) MiB"; docker exec ollama ollama ps
  docker logs ollama 2>&1 | grep -E 'MoE experts in system|moe-hot|model buffer size|KV buffer size|compute buffer size|offloaded' | tail -12
  cleanup; return $rc
}
export R H OUT; export -f vram cleanup ollama_run
step bench-gemma-1 3600 bash -c 'ollama_run "$@"' _ gemma-4-26b-heretic-ara:64k gemma-1
step bench-gemma-2 3600 bash -c 'ollama_run "$@"' _ gemma-4-26b-heretic-ara:64k gemma-2
step bench-q35-1 3600 bash -c 'ollama_run "$@"' _ qwen3.6-35b-heretic:32k q35-1
step bench-q35-2 3600 bash -c 'ollama_run "$@"' _ qwen3.6-35b-heretic:32k q35-2
q38_run() {  # LABEL SPEC: the image's llama-server with Qwen3.8 27B (workspace/scratch/q38/srv.sh), one pass, stop.
  SPEC=$2 NDRAFT=1 $R/workspace/scratch/q38/srv.sh $OUT/run-$1 || { cleanup; return 1; }
  python3 $H/llmbench.py server q38 "$1" $OUT/bench 200; rc=$?
  echo "loaded: VRAM $(vram) MiB"
  docker logs q38srv 2>&1 | grep -E 'model buffer size|KV buffer size|compute buffer size|offloaded|draft acceptance' | tail -10
  cleanup; return $rc
}
export R H OUT; export -f vram cleanup ollama_run q38_run
step bench-q38-plain 7200 bash -c 'q38_run "$@"' _ q38-plain ""
step bench-q38-mtp1 7200 bash -c 'q38_run "$@"' _ q38-mtp1 mtp
echo "LLM DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
[ $FAILS = 0 ]
