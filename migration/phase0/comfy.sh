#!/bin/bash
# comfy.sh [IMAGE] [OUT]: the checks that run in the ComfyUI image (rocm-gfx803-comfyui:latest by default): fp16/fp32
# convolutions, the UNet check, top-k, the attention kernels, the SD 1.5 UNet step time, a fixed SDXL workflow three
# times (the first run warms MIOpen's find database; runs 1 and 2 are the measurement and their difference the
# tolerance) and 20 LoRA training steps. Same step/fault rules as base.sh; outputs under OUT.
set -u
R=$REPO; H=$(cd "$(dirname "$0")" && pwd); W=$(cd "$H/../.." && pwd); T=$W/tools
IMG=${1:-rocm-gfx803-comfyui:latest}
OUT=$(realpath -m "${2:-$R/workspace/baseline-6.4.4/comfy}"); mkdir -p "$OUT"; SUM=$OUT/summary.txt
. $R/container-args.sh; gfx803_gpu_args
M=$R/ComfyUI/models
G=$OUT/g; printf '#!/bin/bash\nexec docker run --rm --label gfx803-phase0 %s -e HOME=/tmp -e MIOPEN_USER_DB_PATH=/tmp/miodb -e MIOPEN_CUSTOM_CACHE_DIR=/tmp/miocache "$@"\n' "${GFX803_ARGS[*]@Q}" > $G; chmod +x $G
vram() { awk '{printf "%d", $1/1048576}' /sys/class/drm/card1/device/mem_info_vram_used; }
faults() { journalctl -k --since "$1" --no-pager 2>/dev/null | grep -iE 'amdgpu.*(fault|timeout|reset)|ring .* timeout|VM_CONTEXT|trap true|GPU reset' ; }
step() {
  local name=$1 secs=$2; shift 2
  [ -e "$OUT/$name.done" ] && return 0
  local since t0 v0 rc f
  since=$(date '+%F %T'); t0=$(date +%s); v0=$(vram)
  timeout "$secs" "$@" > "$OUT/$name.log" 2>&1; rc=$?
  docker ps -q --filter label=gfx803-phase0 | xargs -r docker rm -f >/dev/null
  f=$(faults "$since")
  if [ -n "$f" ]; then
    { echo "FAULT $name rc=$rc ($(( $(date +%s) - t0 )) s): STOPPING"; echo "$f" | tail -5; } | tee -a "$SUM"; exit 2
  fi
  echo "$(date +%T) $name rc=$rc $(( $(date +%s) - t0 ))s vram_before=${v0}MiB :: $(grep -av '^\s*$' "$OUT/$name.log" | tail -1 | cut -c1-200)" | tee -a "$SUM"
  touch "$OUT/$name.done"
}
[ -s "$SUM" ] || echo "image $IMG id $(docker images -q "$IMG") started $(date -Is)" > "$SUM"
C="$G -v $T:/t:ro -v $M:/opt/ComfyUI/models:ro -v $OUT:/o -w /o --entrypoint bash $IMG -c"

step conv_check16_fp16 1800 $C 'mkdir -p /tmp/miodb /tmp/miocache && python3 -u /t/correctness-suite/pytorch/conv_check16.py base fp16'
step conv_check16_fp32 1800 $C 'mkdir -p /tmp/miodb /tmp/miocache && python3 -u /t/correctness-suite/pytorch/conv_check16.py base fp32'
step unet_check 3600 $C 'mkdir -p /tmp/miodb /tmp/miocache && python3 -u /opt/gfx803-training/gfx803_unet_check.py --ckpt /opt/ComfyUI/models/checkpoints/SD15/v1-5-pruned-emaonly.safetensors'
step topk_check 1800 $C 'python3 -u /t/correctness-suite/pytorch/topk_check.py'
step attention_check 1800 $G -v $T:/tools:ro -e GFX803_TOOLS=/tools --entrypoint python3 $IMG -u /tools/correctness-suite/pytorch/attention_check.py
step attention_train_check 1800 $G -v $T:/tools:ro -e GFX803_TOOLS=/tools --entrypoint python3 $IMG -u /tools/correctness-suite/pytorch/attention_train_check.py
step sd15_step 1800 $G -v $T:/tools:ro -v $M:/opt/ComfyUI/models:ro -e NODE=1 -w /tools --entrypoint python3 $IMG -u /tools/unet_breakdown.py

# SDXL: ComfyUI with the image's own command line and only the image's staged custom nodes (the gfx803 node), a fresh
# MIOpen database in OUT/sdxl/miopen, output in OUT/sdxl/out; whole-card VRAM sampled every 0.5 s.
sdxl() {
  local D=$OUT/sdxl; rm -rf "$D"; mkdir -p "$D/out" "$D/miopen/db" "$D/miopen/cache"
  local cmd; cmd=$(docker inspect -f '{{index .Config.Cmd 2}}' "$IMG")
  docker run -d --label gfx803-phase0 --name p0-comfy "${GFX803_ARGS[@]}" -e HOME=/tmp \
    -e MIOPEN_USER_DB_PATH=/mio/db -e MIOPEN_CUSTOM_CACHE_DIR=/mio/cache -v "$D/miopen:/mio" \
    -v "$M:/opt/ComfyUI/models:ro" -v "$D/out:/out" -p 127.0.0.1:8189:8189 "$IMG" \
    sh -c "${cmd/--listen 0.0.0.0/--listen 0.0.0.0 --port 8189 --output-directory /out}" > /dev/null || return 1
  echo "command: ${cmd/--listen 0.0.0.0/--listen 0.0.0.0 --port 8189 --output-directory /out}"
  for i in $(seq 180); do curl -sf 127.0.0.1:8189/system_stats >/dev/null && break; sleep 2; done
  local v0; v0=$(vram); echo "VRAM before the first run: $v0 MiB"
  ( peak=0; while :; do v=$(cat /sys/class/drm/card1/device/mem_info_vram_used); [ "$v" -gt "$peak" ] && peak=$v && echo $peak > "$D/peak"; sleep 0.5; done ) & local mon=$!
  python3 $H/sdxl.py sdxl 3; local rc=$?
  kill $mon
  echo "peak whole-card VRAM: $(( $(cat "$D/peak") / 1048576 )) MiB (desktop and idle use included: $v0 MiB before)"
  docker logs p0-comfy > "$D/comfy.log" 2>&1
  tr '\r' '\n' < "$D/comfy.log" | grep -E '20/20 \[' | awk '!seen[$0]++' | sed 's/^/  sampler: /'
  docker rm -f p0-comfy >/dev/null
  $G -v "$D:/d" --entrypoint python3 "$IMG" -c '
import glob, torch, numpy as np
from safetensors.torch import load_file
from PIL import Image
L = {r: load_file(glob.glob(f"/d/out/latents/sdxl_{r}_*.latent")[0])["latent_tensor"].double() for r in ("run0", "run1", "run2")}
I = {r: np.asarray(Image.open(glob.glob(f"/d/out/sdxl_{r}_*.png")[0])).astype(np.int32) for r in ("run0", "run1", "run2")}
for r, x in L.items():
    print(f"latent {r}: shape {tuple(x.shape)} finite {bool(torch.isfinite(x).all())} mean {x.mean():.6f} std {x.std():.6f}; image mean {I[r].mean():.3f}")
for a, b in (("run1", "run2"), ("run0", "run1")):
    d = (L[a] - L[b]).abs()
    print(f"{a} vs {b}: latent max abs diff {d.max():.3e}, mean abs diff {d.mean():.3e}, max rel {(d.max() / L[a].abs().max()):.3e}; "
          f"image max abs diff {np.abs(I[a] - I[b]).max()}, pixels differing {(I[a] != I[b]).any(-1).mean() * 100:.3f}%")
'
  return $rc
}
export -f sdxl vram; export OUT IMG M H G
step sdxl 3600 bash -c "$(declare -p GFX803_ARGS); sdxl"

step train 3600 env IMAGE=$IMG TRAIN_OUT=$OUT/train bash $T/train_ab.sh baseline
step train_steps 300 python3 $T/train_steps.py $OUT/train/runs/probe-baseline/train.log
step train_tb_loss 300 $G -v $T:/t:ro -v $OUT/train:/tr:ro --entrypoint python3 $IMG /t/train_tb_loss.py /tr/runs/probe-baseline
echo "COMFY DONE $(date -Is)" | tee -a "$SUM"
