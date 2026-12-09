#!/bin/bash
# q4.sh base|kld|srv TAG [extra args]: Qwen4-35B-A3B (the uncensored Q4_K_M file) on IMG's own binaries.
#   base  llama-perplexity on the CPU only (--device none): KL reference logits, 8 x 512 tokens of k-1123/chat-text.txt
#   kld   the same text on the card against that reference (TAG labels the run; extra args go to llama-perplexity)
#   srv   llama-server (container b9-q4srv, -lm none -lzm off, extra args appended) and q4ask.py's sets (SETS,
#         default gen,pp,chat), VRAM watchdog LIMIT (7700 MiB) and peak
# Experts and the n-gram table are read into RAM (-lm none -lzm off): memory-mapped they leave the page cache and
# every token waits on the disk. PMODEL (a path under ollama/) runs another model; DENV adds docker -e settings, HIPLIB mounts a libggml-hip.so over the image's. Output in OUT (default workspace/scratch/rocm10/b9/q4). Run inside gpu-step.sh.
R=$REPO; MD=$R/ollama/import; T=$R/workspace/scratch/k-1123
IMG=${IMG:-b9-ollama:b12973-r5}; OUT=${OUT:-$R/workspace/scratch/rocm10/b9/q4}
M=/m/qwen4-35b-a3b-uncensored/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf; [ -n "$PMODEL" ] && M=/om/$PMODEL
DE=(); for e in $DENV; do DE+=(-e "$e"); done
[ -n "$HIPLIB" ] && DE+=(-v "$HIPLIB:/opt/b1/bin/libggml-hip.so:ro")
MODE=$1 TAG=$2; shift 2; mkdir -p "$OUT/logs" "$OUT/out"; cd "$OUT" || exit 1
. $LLAMA_B12973_TREE/container-args.sh; gfx803_gpu_args
V=/sys/class/drm/card1/device; LIMIT=${LIMIT:-7700}
used() { echo $(( $(cat $V/mem_info_vram_used)/1048576 )); }
RUN=(docker run --name b9-q4-$MODE "${GFX803_ARGS[@]}" -v "$OUT:/w" -v "$MD:/m:ro" -v "$R/ollama:/om:ro" -v "$T:/t:ro" "${DE[@]}"
     -e LD_LIBRARY_PATH=/opt/b1/bin -w /opt/b1/bin)
docker rm -f b9-q4-$MODE >/dev/null 2>&1
case $MODE in
base|kld)
  A=(-m $M -f /t/chat-text.txt -c 512 --chunks 8 -t 8 -lm none -fa on)
  if [ $MODE = base ]; then X=(--device none --kl-divergence-base /w/base-c512.bin)
  else X=(--kl-divergence-base /w/base-c512.bin --kl-divergence); fi
  "${RUN[@]}" --rm --entrypoint /opt/b1/bin/llama-perplexity "$IMG" "${A[@]}" "${X[@]}" "$@" > logs/$MODE-$TAG.log 2>&1; rc=$?
  echo "rc=$rc"; grep -E "Mean +KLD|Mean    KLD|Same top|KLD_99|Mean PPL|PPL\(Q\)|Maximum KLD| nan" logs/$MODE-$TAG.log | head -12
  exit $rc ;;
srv)
  LOG=logs/srv-$TAG.log
  "${RUN[@]}" -d --network host --entrypoint /opt/b1/bin/llama-server "$IMG" -m $M --jinja -c ${CTX:-8192} -np 1 \
    --port 8095 --host 127.0.0.1 -t 8 --no-webui --temp 0 -fa on -lm none -lzm off "$@" >/dev/null || exit 1
  docker logs -f b9-q4-srv > $LOG 2>&1 &
  alive() { [ "$(docker inspect -f '{{.State.Running}}' b9-q4-srv 2>/dev/null)" = true ]; }
  stop() { docker rm -f b9-q4-srv >/dev/null 2>&1; }
  : > logs/vram-$TAG.txt
  ( while alive; do u=$(used); [ "$u" -gt "$LIMIT" ] && { echo "WATCHDOG: VRAM $u > $LIMIT MiB" | tee -a logs/wd-$TAG.txt; stop; break; }
      echo $u >> logs/vram-$TAG.txt; sleep 0.5; done ) & WD=$!
  for i in $(seq 450); do curl -sf -m 2 http://127.0.0.1:8095/health >/dev/null && break
    alive || { echo "SERVER GONE"; grep -iE "error|fail|abort|assert" $LOG | head -8 | cut -c1-240; stop; exit 1; }; sleep 2; done
  curl -sf -m 2 http://127.0.0.1:8095/health >/dev/null || { echo "NOT READY"; stop; exit 1; }
  echo "$TAG loaded $(date +%T), VRAM $(used) MiB"
  python3 -I $LLAMA_B12973_TREE/migration/b9/q4ask.py "$OUT/out/$TAG" 8095 ${SETS:-gen,pp,chat}; rc=$?
  echo "$TAG end, peak VRAM $(sort -n logs/vram-$TAG.txt | tail -1) MiB"
  stop; kill $WD 2>/dev/null; wait 2>/dev/null
  grep -E "graph splits|llama_params_fit|model buffer|KV buffer size|compute buffer size|draft acceptance|accept" $LOG | cut -c1-200 | tail -20
  exit $rc ;;
esac
