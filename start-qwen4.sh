#!/bin/bash
# Serves Qwen4-35B-A3B to OpenAI-compatible clients (Open WebUI and the like) at http://127.0.0.1:8092/v1.
# Ollama 0.40.21 cannot load this model's architecture, so llama-server runs it directly: the rocm-gfx803
# Ollama image's own build (/opt/llama/bin), in the container "qwen4-server".
# Stop Ollama and any other model server first; they share the card's 8 GB.
#
#   ./start-qwen4.sh            start (replaces a running server); loading takes 1-3 minutes
#   ./start-qwen4.sh --stop     stop
#   ./start-qwen4.sh --status   whether it runs
#
# Settings, as environment variables (defaults in brackets):
#   PRESET=long         long context beside a light desktop: CTX=131072 KV=q4_0 UB=1024 (each can still be set)
#   CTX=16384           context size [32768]
#   KV=q4_0             KV cache type [q8_0]
#   UB=1024             prompt batch size [2048]
#   VISION=0            no image input [1]
#   DRAFT=0             without the MTP drafter [1]
#   HEADROOM=1024       VRAM kept free beyond what the desktop uses at start, in MiB [1024]
#   FIT=MIB             the fit's whole VRAM margin instead (overrides HEADROOM)
#   QWEN4_MODEL         the model file, the first part of a split one
#                       [ollama/import/qwen4-35b-a3b-stock/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf]
#   QWEN4_MTP           its MTP draft head [the one mtp-*.gguf beside the model, else mtp-<model file name>]
#   QWEN4_MMPROJ        the vision projector [ollama/import/qwen4-35b-a3b/mmproj-F16.gguf]
#   QWEN4_HOT_DIR       directory with the expert list <model file name>.hot [ollama/moe-hot]; none = no list
#   QWEN4_PROJ          a projection adapter (tools/projection_adapter.py) loaded at strength 0: answers stay the
#                       model's own unless a request asks for it, "lora":[{"id":0,"scale":1}] [none]
#   QWEN4_PROJ_SCALE    the strength requests get when they do not set one [0]
#   QWEN4_ALIAS         model name the server reports [qwen4-35b-a3b]
#   QWEN4_SLOT_DIR      directory where POST /slots/0?action=save|restore keeps conversation states [none]
#   QWEN4_HOST, QWEN4_PORT   where it listens [127.0.0.1, 8092]; QWEN4_HOST=0.0.0.0 exposes it to the network
#   QWEN4_LOAD          how the weights reach RAM: none, mmap or mmap+mlock [mmap+mlock]
#   THREADS             CPU threads for the experts in system RAM: the physical core count [8]
#   QWEN4_IMAGE         the image [rocm-gfx803-ollama:latest]
#   QWEN4_LOG_DIR       where the log goes [workspace/logs]
# Relative defaults are relative to this repository.
#
# The default files: the Q4_K_M upload of Hugging Face ggml-org/Qwen4-35B-A3B-GGUF (three parts, 30.6 GiB) with its
# MTP head mtp-Qwen4-35B-A3B-Q4_0.gguf, and mmproj-F16.gguf of unsloth/Qwen4-35B-A3B-GGUF. The figures below were
# measured with the Q4_K_M of OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF (one file, 33.5 GiB, same architecture).
# Another Q4_K_M of Qwen4-35B-A3B with an MTP head runs the same way: point QWEN4_MODEL and QWEN4_MTP at it.
#
# Settings, measured on an RX 590 with no desktop, against the same server without each:
# - q8_0 KV cache: decode attention runs the gfx803 q8_0 kernel; generation 8k tokens deep 19.6 instead of 16.4
#   tok/s, KL divergence against the CPU unchanged (0.0125).
# - -b/-ub 2048: a long prompt reads 40% faster (2,976 tokens: 392 instead of 281 tok/s), because every batch
#   copies the experts it uses from system RAM to the card once.
# - the calibrated expert list (tools/moe_hot_calibrate.py makes one): the VRAM left after the dense weights holds
#   the most-used experts of every layer and the CPU computes the others; generation +7% with 2.9 GB of them,
#   +9.5% with 3.6 GB.
# - the MTP drafter, one token per step: short answers 31.5 instead of 27.1 tok/s.
# - PRESET=long, measured with 500 MiB held for a light desktop (labwc): every layer stays on the card, peak 7.7 GB;
#   generation 29 tok/s at 8k tokens deep, 28 at 32k, 29 at 64k, 27 at 98k and 127k; a code planted in the text is
#   still found at 127k. The q4_0 cache needs the gfx803 q4_0 decode attention kernel (patch 190), and past 8k
#   keys the decode reads only the keys the model's indexer lists (patch 199); the smaller batch keeps the compute
#   buffer, which grows with the context, from pushing layers off the card.
# Experts and the n-gram table are held in RAM (-lzm off): read from disk on demand, the n-gram table makes every
# token wait on the disk (4-7 tok/s instead of 27-31). How they get there is QWEN4_LOAD, measured headless on an HDD
# array: none copies the file into private memory and none of it stays in the page cache, so every start reads the
# whole file again (33.5 GiB: 170-175 s). mmap+mlock, the default, serves the experts from the page cache and locks them while the server runs
# (the same RAM as none): a restart while the file is still cached is ready in about 18 s; prompts read
# 5% slower (9.7k tokens: 335 instead of 353 tok/s), because the experts are then not in pinned host memory;
# generation is unchanged. mmap without the lock restarts in 9 s, but under memory pressure the kernel may evict
# the experts and tokens wait on the disk again. Sampling is the model card's thinking preset, set here so that
# clients need no per-model settings.
set -euo pipefail

R="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
I=$R/ollama/import
MODEL=$(realpath -m "${QWEN4_MODEL:-$I/qwen4-35b-a3b-stock/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf}")
if [ -z "${QWEN4_MTP:-}" ]; then
  shopt -s nullglob; M=("$(dirname "$MODEL")"/mtp-*.gguf); shopt -u nullglob
  if [ ${#M[@]} = 1 ]; then QWEN4_MTP=${M[0]}; else QWEN4_MTP=$(dirname "$MODEL")/mtp-$(basename "$MODEL"); fi
fi
MTP=$(realpath -m "$QWEN4_MTP")
MMPROJ=$(realpath -m "${QWEN4_MMPROJ:-$I/qwen4-35b-a3b/mmproj-F16.gguf}")
HOT=${QWEN4_HOT_DIR:-$R/ollama/moe-hot}
ALIAS=${QWEN4_ALIAS:-qwen4-35b-a3b}
HOST=${QWEN4_HOST:-127.0.0.1}; PORT=${QWEN4_PORT:-8092}
CHECK=$HOST; [ "$HOST" = 0.0.0.0 ] && CHECK=127.0.0.1
IMAGE=${QWEN4_IMAGE:-rocm-gfx803-ollama:latest}
LOGD=${QWEN4_LOG_DIR:-$R/workspace/logs}; LOG=$LOGD/qwen4-server.log
NAME=qwen4-server
if [ "${PRESET:-}" = long ]; then CTX=${CTX:-131072}; KV=${KV:-q4_0}; UB=${UB:-1024}
elif [ -n "${PRESET:-}" ]; then echo "start-qwen4: unknown PRESET=$PRESET (long)" >&2; exit 1; fi
. "$R/container-args.sh"

stop() { docker rm -f "$NAME" >/dev/null 2>&1 || true; }
case "${1:-}" in
  --stop) stop; echo "stopped"; exit 0 ;;
  --status) if curl -sf -m 2 "http://$CHECK:$PORT/health" >/dev/null; then echo "qwen4-server: answering at :$PORT"
            else echo "qwen4-server: not answering"; exit 1; fi; exit 0 ;;
  -h|--help) sed -n '2,64p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
esac
stop
mkdir -p "$LOGD"

need() { [ -f "$1" ] || { echo "start-qwen4: $1 not found ($2)" >&2; exit 1; }; }
need "$MODEL" "set QWEN4_MODEL"
docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "start-qwen4: image $IMAGE not found (Dockerfile-Ollama)" >&2; exit 1; }

MOUNTS=(-v "$(dirname "$MODEL"):/m:ro")
D=()
if [ "${DRAFT:-1}" != 0 ]; then
  need "$MTP" "set QWEN4_MTP, or DRAFT=0"
  MOUNTS+=(-v "$(dirname "$MTP"):/d:ro")
  D=(-md "/d/$(basename "$MTP")" --spec-type draft-mtp --spec-draft-n-max 1)
fi
# The projector runs on the CPU: on the card it would take about 850 MiB from the experts, and an image is read
# once per question.
V=()
if [ "${VISION:-1}" != 0 ]; then
  need "$MMPROJ" "set QWEN4_MMPROJ, or VISION=0"
  MOUNTS+=(-v "$(dirname "$MMPROJ"):/p:ro")
  V=(--mmproj "/p/$(basename "$MMPROJ")" --no-mmproj-offload)
fi
L=()
if [ "$HOT" != none ] && [ -f "$HOT/$(basename "$MODEL").hot" ]; then
  MOUNTS+=(-v "$(realpath "$HOT"):/hot:ro")
  L=(--moe-cache-list /hot --moe-cache-cpu-share 1)
fi
PJ=()
if [ -n "${QWEN4_PROJ:-}" ]; then
  PROJ=$(realpath -m "$QWEN4_PROJ")
  need "$PROJ" "set QWEN4_PROJ to an existing adapter, or leave it unset"
  MOUNTS+=(-v "$(dirname "$PROJ"):/a:ro")
  # A projection adapter keeps the expert list in use; a LoRA adapter would turn it off.
  PJ=(--lora-scaled "/a/$(basename "$PROJ"):${QWEN4_PROJ_SCALE:-0}")
fi
# mlock locks the whole mapped expert set, far beyond Docker's default locked-memory limit.
LM=()
LOAD=${QWEN4_LOAD:-mmap+mlock}
case "$LOAD" in
  none|mmap) ;;
  mmap+mlock) LM=(--ulimit memlock=-1:-1) ;;
  *) echo "start-qwen4: unknown QWEN4_LOAD=$LOAD (none, mmap, mmap+mlock)" >&2; exit 1 ;;
esac
SL=()
if [ -n "${QWEN4_SLOT_DIR:-}" ]; then
  mkdir -p "$QWEN4_SLOT_DIR"
  MOUNTS+=(-v "$(realpath "$QWEN4_SLOT_DIR"):/slots")
  SL=(--slot-save-path /slots)
fi

# The fit leaves the desktop in use now plus HEADROOM free (container-args.sh). With the expert list it then puts
# every routed expert in system RAM and fills the VRAM left with listed experts, so the margin also has to hold
# what the fit does not plan: the larger batch's scratch and the card's spill buffers.
FITT=${FIT:-$(gfx803_fit_target "${HEADROOM:-1024}")}
gfx803_gpu_args
docker run -d --name "$NAME" --restart no "${GFX803_ARGS[@]}" "${LM[@]}" --network host "${MOUNTS[@]}" \
  -e LD_LIBRARY_PATH=/opt/llama/bin --entrypoint /opt/llama/bin/llama-server "$IMAGE" \
  -m "/m/$(basename "$MODEL")" "${D[@]}" "${V[@]}" -a "$ALIAS" -fa on -c "${CTX:-32768}" -lm "$LOAD" -lzm off \
  -np 1 -t "${THREADS:-8}" --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --jinja --no-webui --host "$HOST" --port "$PORT" \
  -fitt "$FITT" -ctk "${KV:-q8_0}" -ctv "${KV:-q8_0}" -b "${UB:-2048}" -ub "${UB:-2048}" "${L[@]}" "${PJ[@]}" "${SL[@]}" >/dev/null
( docker logs -f "$NAME" > "$LOG" 2>&1 & )
alive() { [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" = true ]; }
for _ in $(seq 360); do
  if curl -sf -m 2 "http://$CHECK:$PORT/health" >/dev/null; then
    echo "$ALIAS at http://$HOST:$PORT/v1 (log: $LOG)"; exit 0
  fi
  alive || { echo "start-qwen4: the server exited:" >&2; tail -5 "$LOG" >&2; stop; exit 1; }
  sleep 2
done
echo "start-qwen4: not healthy after 12 minutes (log: $LOG)" >&2; exit 1
