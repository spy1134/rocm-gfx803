#!/bin/bash
# q4vk.sh TAG [extra args]: the Vulkan reference for q4.sh srv. Same model, context, sampling and q4ask.py sets, run
# by the host Vulkan build of the Qwen4 bring-up (workspace/scratch/q4/build-vk, mainline b12997) with the placement
# switch it needs on cards whose host-visible VRAM is only 256 MiB. Output next to q4.sh's (OUT). Run inside gpu-step.sh.
R=$REPO; MD=$R/ollama/import; BIN=$R/workspace/scratch/q4/build-vk/bin
OUT=${OUT:-$R/workspace/scratch/rocm10/b9/q4}; TAG=$1; shift
M=qwen4-35b-a3b-uncensored/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf
mkdir -p "$OUT/logs" "$OUT/out"; cd "$OUT" || exit 1
V=/sys/class/drm/card1/device; LIMIT=${LIMIT:-7700}; LOG=logs/srv-$TAG.log
used() { echo $(( $(cat $V/mem_info_vram_used)/1048576 )); }
GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1 setsid "$BIN/llama-server" -m $MD/$M --jinja -c ${CTX:-8192} -np 1 --port 8096 \
  --host 127.0.0.1 -t 8 --no-webui --temp 0 -fa on -lm none -lzm off "$@" > $LOG 2>&1 & P=$!
alive() { kill -0 $P 2>/dev/null; }
stop() { kill $P 2>/dev/null; for i in $(seq 30); do alive || break; sleep 1; done; kill -9 $P 2>/dev/null; }
: > logs/vram-$TAG.txt
( while alive; do u=$(used); [ "$u" -gt "$LIMIT" ] && { echo "WATCHDOG: VRAM $u > $LIMIT MiB" | tee -a logs/wd-$TAG.txt; kill $P; break; }
    echo $u >> logs/vram-$TAG.txt; sleep 0.5; done ) & WD=$!
for i in $(seq 450); do curl -sf -m 2 http://127.0.0.1:8096/health >/dev/null && break
  alive || { echo "SERVER GONE"; grep -iE "error|fail|abort|assert" $LOG | head -8 | cut -c1-240; exit 1; }; sleep 2; done
curl -sf -m 2 http://127.0.0.1:8096/health >/dev/null || { echo "NOT READY"; stop; exit 1; }
echo "$TAG loaded $(date +%T), VRAM $(used) MiB"
python3 -I $LLAMA_B12973_TREE/migration/b9/q4ask.py "$OUT/out/$TAG" 8096 ${SETS:-gen,pp,chat}; rc=$?
echo "$TAG end, peak VRAM $(sort -n logs/vram-$TAG.txt | tail -1) MiB"
stop; kill $WD 2>/dev/null; wait 2>/dev/null
grep -E "draft acceptance" $LOG | cut -c1-200 | tail -3
exit $rc
