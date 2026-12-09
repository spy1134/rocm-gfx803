#!/bin/bash
# Serves Qwen4-35B-A3B (the uncensored Q4_K_M file in ollama/import/qwen4-35b-a3b-uncensored/) to
# OpenAI-compatible clients (Open WebUI) at http://127.0.0.1:8092/v1 as model "qwen4-35b-a3b-uncensored".
# Ollama 0.40.21 cannot load this file's architecture, so llama-server runs it directly: by default the
# rocm-gfx803 Ollama image's own build (/opt/llama/bin) in the container "qwen4-server".
# Stop Ollama and any other model server first; they share the card's 8 GB.
#
#   ./start-qwen4.sh            start (replaces a running server); loading takes 1-3 minutes
#   ./start-qwen4.sh --stop     stop
#   ./start-qwen4.sh --status   whether it runs
#   CTX=16384 ./start-qwen4.sh     context size (default 32768)
#   VISION=0 ./start-qwen4.sh      no image input
#   DRAFT=0 ./start-qwen4.sh       without the MTP drafter
#   HEADROOM=1024 ./start-qwen4.sh VRAM kept free beyond what the desktop uses at start, in MiB (default below)
#   FIT=MIB ./start-qwen4.sh       the fit's whole VRAM margin instead (overrides HEADROOM)
#   BACKEND=vk ./start-qwen4.sh    stock llama.cpp b12997 on the host's Vulkan driver (RADV) instead of ROCm
#                                  (QWEN4_VK_BUILD: its build directory)
# Log: workspace/logs/qwen4-server.log in this repository.
#
# Settings, measured on an RX 590 with no desktop (ROCm, against the same server without them):
# - q8_0 KV cache: decode attention runs the gfx803 q8_0 kernel; generation 8k tokens deep 19.6 instead of 16.4
#   tok/s, KL divergence against the CPU unchanged (0.0125).
# - -b/-ub 2048: a long prompt reads 40% faster (2,976 tokens: 392 instead of 281 tok/s), because every batch
#   copies the experts it uses from system RAM to the card once.
# - the calibrated expert list (ollama/moe-hot/<model file>.hot): the VRAM left after the dense weights holds the
#   most-used experts of every layer and the CPU computes the others; generation +7% with 2.9 GB of them, +9.5%
#   with 3.6 GB.
# - the MTP drafter, one token per step: generation 24.5 instead of 20.3 tok/s at 81% acceptance.
# Experts and the n-gram table are read into RAM at start (-lm none -lzm off). Left memory-mapped they fall out of
# the page cache and every token waits on the disk (4-7 tok/s instead of 18-22). Sampling is the model card's
# thinking preset, set here so that clients need no per-model settings.
set -euo pipefail

R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
I=$R/ollama/import
IMAGE=${QWEN4_IMAGE:-rocm-gfx803-ollama:latest}
VK=${QWEN4_VK_BUILD:-$R/workspace/scratch/q4/build-vk}
LOGD=$R/workspace/logs; LOG=$LOGD/qwen4-server.log; PID=$LOGD/qwen4-server.pid
NAME=qwen4-server
. "$R/container-args.sh"

stop() {
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  if [ -f "$PID" ] && kill -0 "$(cat "$PID")" 2>/dev/null; then
    kill "$(cat "$PID")"
    for _ in $(seq 30); do kill -0 "$(cat "$PID")" 2>/dev/null || break; sleep 1; done
  fi
  rm -f "$PID"
}
case "${1:-}" in
  --stop) stop; echo "stopped"; exit 0 ;;
  --status) if curl -sf -m 2 http://127.0.0.1:8092/health >/dev/null; then echo "qwen4-server: answering at :8092"
            else echo "qwen4-server: not answering"; exit 1; fi; exit 0 ;;
  -h|--help) sed -n '2,32p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
esac
stop
mkdir -p "$LOGD"

M=qwen4-35b-a3b-uncensored/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf
[ -f "$I/$M" ] || { echo "start-qwen4: $I/$M not found; fetch it with $I/qwen4-35b-a3b-uncensored/fetch.sh" >&2; exit 1; }
D=(-md MDIR/qwen4-35b-a3b-uncensored/mtp-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf --spec-type draft-mtp --spec-draft-n-max 1)
[ "${DRAFT:-1}" = 0 ] && D=()
# The projector runs on the CPU: on the card it would take about 850 MiB from the experts, and an image is read
# once per question.
V=(--mmproj MDIR/qwen4-35b-a3b/mmproj-F16.gguf --no-mmproj-offload)
[ "${VISION:-1}" = 0 ] && V=()
ARGS=(-a qwen4-35b-a3b-uncensored -fa on -c "${CTX:-32768}" -lm none -lzm off -np 1 -t 8
      --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --jinja --no-webui --host 127.0.0.1 --port 8092)

if [ "${BACKEND:-rocm}" = vk ]; then
  [ -x "$VK/bin/llama-server" ] || { echo "start-qwen4: no Vulkan build at $VK" >&2; exit 1; }
  # Stock llama.cpp on Vulkan has no expert list and keeps f16 KV and its default batch. This card exposes only
  # 256 MiB of host-visible VRAM, and without GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM the driver places buffers that
  # ask for it in system memory (GTT) instead.
  GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1 nohup "$VK/bin/llama-server" -m "$I/$M" "${D[@]//MDIR/$I}" \
    "${V[@]//MDIR/$I}" "${ARGS[@]}" -fitt "${FIT:-2048}" > "$LOG" 2>&1 &
  echo $! > "$PID"
  alive() { kill -0 "$(cat "$PID")" 2>/dev/null; }
else
  docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "start-qwen4: image $IMAGE not found (Dockerfile-Ollama)" >&2; exit 1; }
  # The fit leaves the desktop in use now plus HEADROOM free (container-args.sh). With the expert list it then
  # puts every routed expert in system RAM and fills the VRAM left with listed experts, so the margin also has to
  # hold what the fit does not plan: the larger batch's scratch and the card's spill buffers.
  FITT=${FIT:-$(gfx803_fit_target "${HEADROOM:-1024}")}
  gfx803_gpu_args
  docker run -d --name "$NAME" --restart no "${GFX803_ARGS[@]}" --network host -v "$I:/m:ro" \
    -v "$R/ollama/moe-hot:/hot:ro" -e LD_LIBRARY_PATH=/opt/llama/bin \
    --entrypoint /opt/llama/bin/llama-server "$IMAGE" \
    -m "/m/$M" "${D[@]//MDIR//m}" "${V[@]//MDIR//m}" "${ARGS[@]}" -fitt "$FITT" \
    -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 --moe-cache-list /hot --moe-cache-cpu-share 1 >/dev/null
  ( docker logs -f "$NAME" > "$LOG" 2>&1 & )
  alive() { [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" = true ]; }
fi
for _ in $(seq 360); do
  if curl -sf -m 2 http://127.0.0.1:8092/health >/dev/null; then
    echo "qwen4-35b-a3b-uncensored at http://127.0.0.1:8092/v1 (log: $LOG)"; exit 0
  fi
  alive || { echo "start-qwen4: the server exited:" >&2; tail -5 "$LOG" >&2; stop; exit 1; }
  sleep 2
done
echo "start-qwen4: not healthy after 12 minutes (log: $LOG)" >&2; exit 1
