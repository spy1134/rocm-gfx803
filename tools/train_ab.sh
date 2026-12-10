#!/bin/bash
# train_ab.sh LABEL [extra train_network.py args]: a 20-step gfx803-train LoRA run on the Sherlock data set in the
# ComfyUI image, with its own MIOpen find database per LABEL, run records and checkpoints in TRAIN_OUT. Samples whole-card
# VRAM on the host and prints the peak; tools/train_steps.py reads the step times and losses from the run's log.
#   IMAGE=...      image to run (default rocm-gfx803-comfyui:latest)
#   DATA_ROOT=...  the tree that holds workspace/training_data and ComfyUI/models (default: this repository)
#   TRAIN_OUT=...  where runs/, output/ and the console log go (default DATA_ROOT/workspace/train-ab)
#   CARD=card1     the DRM card whose VRAM use is sampled (/sys/class/drm/CARD)
#   FRESH_DB=1     start from an empty MIOpen find database; otherwise the one left by an earlier run of LABEL is
#                  reused. A cold database costs a kernel search on every new bucket shape (50-100 s each here).
#   MIOPEN_LIB, SHIM, WRAPPER mount a replacement libMIOpen, SGEMM shim or gfx803-train.sh; DENV adds one variable.
# A training step peaks near 5 GB on the card; with a desktop on the same card, check what it holds first.
R=${DATA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
S=${TRAIN_OUT:-$R/workspace/train-ab}
label=$1; shift
mkdir -p "$S/runs" "$S/output" "$S/miodb" "$S/miocache"
. $R/container-args.sh; gfx803_gpu_args
[ -n "${DENV:-}" ] && GFX803_ARGS+=(-e "$DENV")
[ -n "${MIOPEN_LIB:-}" ] && GFX803_ARGS+=(-v "$MIOPEN_LIB:/opt/rocm/core-10.2/lib/libMIOpen.so.1:ro")
[ -n "${SHIM:-}" ] && GFX803_ARGS+=(-v "$SHIM:/opt/rocm/core-10.2/lib/libgfx803_sgemm_shim_batched.so:ro")
[ -n "${WRAPPER:-}" ] && GFX803_ARGS+=(-v "$WRAPPER:/opt/gfx803-training/gfx803-train.sh:ro")
rm -rf "$S/runs/probe-$label" "$S/output/probe-$label"
[ "${FRESH_DB:-0}" = 1 ] && rm -rf "$S/miodb/$label" "$S/miocache/$label"
mkdir -p "$S/miodb/$label" "$S/miocache/$label"
vram=/sys/class/drm/${CARD:-card1}/device/mem_info_vram_used; peak=0
( while :; do v=$(cat $vram); [ "$v" -gt "$peak" ] && peak=$v && echo $peak > "$S/peak-$label"; sleep 0.5; done ) & mon=$!
base=$(cat $vram); echo "$base" > "$S/peak-$label"
docker run --rm "${GFX803_ARGS[@]}" -e GFX803_TRAIN_NO_MENU=1 \
  -e MIOPEN_USER_DB_PATH=/train/miodb/$label -e MIOPEN_CUSTOM_CACHE_DIR=/train/miocache/$label \
  -v $R/workspace:/workspace -v "$S":/train -v "$S/runs":/workspace/runs -v "$S/output":/workspace/output \
  -v $R/ComfyUI/models:/opt/ComfyUI/models:ro --entrypoint bash ${IMAGE:-rocm-gfx803-comfyui:latest} -c \
  "gfx803-train --data Sherlock --name probe-$label --steps 20 --save-every 1000 --resume never ${WRAP_ARGS:-} -- $* " > "$S/console-$label.log" 2>&1
rc=$?; kill $mon 2>/dev/null
log=$S/runs/probe-$label/train.log
echo "$label: exit $rc, card VRAM idle $((base/1048576)) MiB, peak $(( $(cat "$S/peak-$label")/1048576 )) MiB, log $log"
grep -iE "error|Traceback|nan" "$log" 2>/dev/null | grep -v "nan_retries\|NaN guard" | head -3
