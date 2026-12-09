#!/bin/bash
# gate.sh IMAGE [OUT] [STEP...]: the A7 gate on a ComfyUI image built from Dockerfile-ComfyUI on the 10.2 base.
# The checks are those of migration/phase0/comfy.sh for the same workloads, against migration/BASELINE.md:
#   kernels    the image's own gfx803 attention, GEGLU and norm libraries, copied out of the image into OUT/tools with
#              the Python loaders and checks of this tree (the layout phase 0 read from the main tree's tools/)
#   verify     verify.py (GEMM, conv, rocBLAS solution tables)
#   attention_check, attention_train_check, unet_check, sd15_step
#   sdxl       the fixed SDXL workflow, three runs in one ComfyUI container, with the gfx803 attention node only,
#              as in phase 0; sdxl_compare then holds the latents against the baseline's
#   train_cold, train_warm   20 LoRA steps (tools/train_ab.sh) with an empty and then the filled MIOpen database
#   klog       GPU lines in the kernel log over the whole gate
# Every card step is one container started through workspace/gpu-step.sh, which serialises the card, refuses to
# start while a hold is set, and sets the hold on a GPU message in the kernel log (exit 76): the gate stops at
# the first 75 or 76. Steps marked heavy run with GPU_HEAVY=1. A step that passed leaves OUT/NAME.done and is
# skipped when the gate runs again. Steps whose time is a result (sd15_step, sdxl, train_warm) start only with the
# one-minute load average at or below LOAD_MAX (4); a run that ends above it is repeated while the 30-minute window
# lasts, and is recorded as "contended" otherwise.
set -u
R=$REPO; H=$(cd "$(dirname "$0")" && pwd); W=$(cd "$H/../.." && pwd); T=$W/tools
GS=$R/workspace/gpu-step.sh
IMG=${1:?image}
OUT=$(realpath -m "${2:-$R/workspace/scratch/rocm10/a7/gate}"); mkdir -p "$OUT"; SUM=$OUT/summary.txt
shift $(( $# >= 2 ? 2 : 1 ))
ONLY=" $* "
BASE=$R/workspace/baseline-6.4.4/comfy
LOAD_MAX=${LOAD_MAX:-4}
# The SDXL step runs ComfyUI as a named container; a gate driver of another phase passes its own name.
CN=${COMFY_NAME:-a7-comfy}
. $R/container-args.sh; gfx803_gpu_args
M=$R/ComfyUI/models
TB=$OUT/tools
G=$OUT/g; printf '#!/bin/bash\nexec docker run --rm --label gfx803-a7 %s -e HOME=/tmp -e MIOPEN_USER_DB_PATH=/tmp/miodb -e MIOPEN_CUSTOM_CACHE_DIR=/tmp/miocache "$@"\n' "${GFX803_ARGS[*]@Q}" > $G; chmod +x $G
load1() { cut -d' ' -f1 /proc/loadavg; }
quiet() { awk -v l="$(load1)" -v m="$LOAD_MAX" 'BEGIN {exit !(l <= m)}'; }
FAILS=0

# step NAME SECONDS heavy|light|none timed|untimed COMMAND...
step() {
  local name=$1 secs=$2 kind=$3 timed=$4; shift 4
  [ "$ONLY" != "  " ] && [[ "$ONLY" != *" $name "* ]] && return 0
  [ -e "$OUT/$name.done" ] && return 0
  local t0 rc st deadline=$(( $(date +%s) + 1800 )) l0 l1 note=""
  while :; do
    if [ "$timed" = timed ]; then
      until quiet || [ "$(date +%s)" -ge "$deadline" ]; do sleep 15; done
    fi
    l0=$(load1); t0=$(date +%s)
    case $kind in
      heavy) GPU_HEAVY=1 "$GS" "$secs" "$@" > "$OUT/$name.log" 2>&1 ;;
      light) "$GS" "$secs" "$@" > "$OUT/$name.log" 2>&1 ;;
      none)  timeout "$secs" "$@" > "$OUT/$name.log" 2>&1 ;;
    esac
    rc=$?; l1=$(load1)
    docker ps -q --filter label=gfx803-a7 | xargs -r docker rm -f >/dev/null
    if [ $rc = 75 ] || [ $rc = 76 ]; then
      echo "$(date +%T) STOP $name rc=$rc ($( [ $rc = 76 ] && echo 'GPU message in the kernel log, hold set' || echo 'not run: hold or no-heavy flag')) :: $(grep -a 'gpu-step' "$OUT/$name.log" | tail -2 | tr '\n' ' ')" | tee -a "$SUM"
      exit $rc
    fi
    [ "$timed" = timed ] || break
    if awk -v a="$l0" -v b="$l1" -v m="$LOAD_MAX" 'BEGIN {exit !(a <= m && b <= m)}'; then note="load $l0/$l1"; break; fi
    note="load $l0/$l1"
    [ $rc = 0 ] && [ "$(date +%s)" -lt "$deadline" ] || { note="contended: $note"; break; }
    cp "$OUT/$name.log" "$OUT/$name.contended-$(date +%H%M%S).log"
  done
  local tb ig
  tb=$(grep -ac 'Traceback (most recent call last)' "$OUT/$name.log"); ig=$(grep -ac '^Exception ignored in' "$OUT/$name.log")
  # A traceback printed by "Exception ignored in" comes from a destructor at interpreter exit, after the work is done.
  if [ $rc = 0 ] && [ "$tb" -le "$ig" ]; then st=ok; else st=FAILED; FAILS=$((FAILS+1)); fi
  echo "$(date +%T) $st $name rc=$rc $(( $(date +%s) - t0 ))s ${note:+($note) }:: $(grep -av '^\s*$' "$OUT/$name.log" | grep -av '^gpu-step: end' | tail -1 | cut -c1-200)" | tee -a "$SUM"
  [ $st = ok ] && touch "$OUT/$name.done"
}
[ -s "$SUM" ] || echo "image $IMG id $(docker images -q "$IMG") started $(date -Is)" > "$SUM"

# The image's kernel libraries with this tree's loaders and checks, laid out as phase 0 found them in tools/.
kernels() {
  local c
  mkdir -p "$TB/ComfyUI-gfx803-attention" "$TB/correctness-suite"
  cp -a "$T/correctness-suite/pytorch" "$TB/correctness-suite/"
  cp "$T"/gfx803_attention.py "$T"/gfx803_geglu.py "$T"/gfx803_norm.py "$T"/unet_breakdown.py "$TB/"
  cp "$T/ComfyUI-gfx803-attention/__init__.py" "$T"/gfx803_attention.py "$T"/gfx803_geglu.py "$T"/gfx803_norm.py \
     "$TB/ComfyUI-gfx803-attention/"
  c=$(docker create "$IMG") || return 1
  for f in libgfx803_attn.so libgfx803_geglu.so libgfx803_norm.so; do
    docker cp "$c:/opt/gfx803-attn/$f" "$TB/$f" && cp "$TB/$f" "$TB/ComfyUI-gfx803-attention/$f" || { docker rm "$c" >/dev/null; return 1; }
  done
  docker rm "$c" >/dev/null
  md5sum "$TB"/*.so
  readelf -d "$TB/libgfx803_attn.so" | grep NEEDED
}
export -f kernels; export T TB IMG
step kernels 300 none untimed bash -c kernels

step verify 900 light untimed $G -v "$W:/r:ro" -w /r --entrypoint python3 "$IMG" -u verify.py
step attention_check 1800 heavy untimed $G -v $TB:/tools:ro -e GFX803_TOOLS=/tools --entrypoint python3 "$IMG" -u /tools/correctness-suite/pytorch/attention_check.py
step attention_train_check 1800 heavy untimed $G -v $TB:/tools:ro -e GFX803_TOOLS=/tools --entrypoint python3 "$IMG" -u /tools/correctness-suite/pytorch/attention_train_check.py
step unet_check 3600 heavy untimed $G -v $M:/opt/ComfyUI/models:ro --entrypoint bash "$IMG" -c 'mkdir -p /tmp/miodb /tmp/miocache && python3 -u /opt/gfx803-training/gfx803_unet_check.py --ckpt /opt/ComfyUI/models/checkpoints/SD15/v1-5-pruned-emaonly.safetensors'

# unet_breakdown.py's result is a step time. At interpreter exit ComfyUI's ModelPatcher.__del__ raises "Exception
# ignored in ... ON_DETACH" after the work is done; any other traceback fails the step. The node must report its
# library loaded: without it the step times PyTorch's attention.
sd15() {
  $G -v $TB:/tools:ro -v $M:/opt/ComfyUI/models:ro -e NODE=1 -w /tools --entrypoint python3 $IMG -u /tools/unet_breakdown.py > $OUT/sd15_step.raw 2>&1
  local rc=$? tb ig; tb=$(grep -ac 'Traceback (most recent call last)' $OUT/sd15_step.raw); ig=$(grep -ac '^Exception ignored in' $OUT/sd15_step.raw)
  grep -a 'attention node loaded\|Native library\|Hooked' $OUT/sd15_step.raw
  grep -aq 'Native library not found' $OUT/sd15_step.raw && { echo "the node did not load its library"; return 1; }
  [ "$tb" -gt "$ig" ] && { echo "traceback in sd15_step.raw"; return 1; }
  grep -a 'step without hooks' $OUT/sd15_step.raw || return 1
  return $rc
}
export -f sd15; export OUT G M
step sd15_step 1800 heavy timed bash -c sd15

# SDXL as in phase 0: ComfyUI with the image's own command line and one custom node, the gfx803 attention node
# (here the image's own build of it, OUT/tools/ComfyUI-gfx803-attention, read-only); fresh user and input folders
# and a fresh MIOpen database in OUT/sdxl, output in OUT/sdxl/out; whole-card VRAM sampled every 0.5 s. The first of
# three runs fills the MIOpen database; runs 1 and 2 are the measurement.
sdxl() {
  docker rm -f "$CN" >/dev/null 2>&1
  local D=$OUT/sdxl; rm -rf "$D"; mkdir -p "$D/out" "$D/miopen/db" "$D/miopen/cache" "$D/user" "$D/input"
  local cmd; cmd=$(docker inspect -f '{{index .Config.Cmd 2}}' "$IMG")
  docker run -d --label gfx803-a7 --name "$CN" "${GFX803_ARGS[@]}" -e HOME=/tmp \
    -e MIOPEN_USER_DB_PATH=/mio/db -e MIOPEN_CUSTOM_CACHE_DIR=/mio/cache -v "$D/miopen:/mio" \
    -v "$M:/opt/ComfyUI/models:ro" -v "$D/out:/out" -v "$D/user:/opt/ComfyUI/user" -v "$D/input:/opt/ComfyUI/input" \
    -v "$TB/ComfyUI-gfx803-attention:/opt/ComfyUI/custom_nodes/ComfyUI-gfx803-attention:ro" \
    -p 127.0.0.1:8189:8189 "$IMG" \
    sh -c "${cmd/--listen 0.0.0.0/--listen 0.0.0.0 --port 8189 --output-directory /out}" > /dev/null || return 1
  echo "command: ${cmd/--listen 0.0.0.0/--listen 0.0.0.0 --port 8189 --output-directory /out}"
  for i in $(seq 180); do curl -sf 127.0.0.1:8189/system_stats >/dev/null && break
    docker ps -q -f name="^$CN\$" | grep -q . || { echo "ComfyUI exited"; docker logs "$CN" 2>&1 | tail -20; return 1; }; sleep 2; done
  curl -sf 127.0.0.1:8189/system_stats >/dev/null || { docker logs "$CN" 2>&1 | tail -20; return 1; }
  docker logs "$CN" 2>&1 | grep -E 'gfx803|IMPORT FAILED|Import times|DynamicVRAM|Dynamic vram' | head -12
  local v0; v0=$(awk '{printf "%d", $1/1048576}' /sys/class/drm/card1/device/mem_info_vram_used); echo "VRAM before the first run: $v0 MiB"
  ( peak=0; while :; do v=$(cat /sys/class/drm/card1/device/mem_info_vram_used); [ "$v" -gt "$peak" ] && peak=$v && echo $peak > "$D/peak"; sleep 0.5; done ) & local mon=$!
  python3 $PH0/sdxl.py sdxl 3; local rc=$?
  kill $mon
  echo "peak whole-card VRAM: $(( $(cat "$D/peak") / 1048576 )) MiB (desktop and idle use included: $v0 MiB before)"
  # ComfyUI holds a custom node's printed lines until the process exits; SIGINT ends it the way Ctrl-C does, so
  # the node's report of what it hooked reaches the log.
  docker kill -s INT "$CN" >/dev/null; timeout 60 docker wait "$CN" >/dev/null
  docker logs "$CN" > "$D/comfy.log" 2>&1
  tr '\r' '\n' < "$D/comfy.log" | grep -E '20/20 \[|Prompt executed' | awk '!seen[$0]++' | sed 's/^/  sampler: /'
  grep -a -E '^\[(ComfyUI-)?gfx803_?[a-z-]*\]' "$D/comfy.log"
  docker rm -f "$CN" >/dev/null
  grep -aq 'Hooked ComfyUI attention_split' "$D/comfy.log" || { echo "the gfx803 attention node did not hook ComfyUI"; return 1; }
  return $rc
}
PH0=$(cd "$H/../phase0" && pwd)
export -f sdxl; export PH0 H CN
step sdxl 3600 heavy timed bash -c "$(declare -p GFX803_ARGS); sdxl"
step sdxl_compare 600 none untimed docker run --rm -v "$OUT/sdxl/out:/n:ro" -v "$BASE/sdxl/out:/b:ro" -v "$H:/a7:ro" \
  --entrypoint python3 "$IMG" -u /a7/sdxl_compare.py /n /b

# Training twice under one label, as in phase 0: an empty MIOpen find database (cold), then the one it filled (warm),
# which is the speed compared with the baseline.
for t in cold warm; do
  timed=untimed; [ $t = warm ] && timed=timed
  step train_$t 3600 heavy $timed env IMAGE=$IMG TRAIN_OUT=$OUT/train FRESH_DB=$([ $t = cold ] && echo 1 || echo 0) bash $T/train_ab.sh a7
  if [ -e "$OUT/train_$t.done" ] && [ ! -d "$OUT/train/runs-$t" ]; then cp -a "$OUT/train/runs/probe-a7" "$OUT/train/runs-$t"; fi
  step train_steps_$t 300 none untimed python3 $T/train_steps.py $OUT/train/runs-$t/train.log
  step train_tb_loss_$t 300 none untimed docker run --rm -v $T:/t:ro -v $OUT/train:/tr:ro --entrypoint python3 "$IMG" /t/train_tb_loss.py /tr/runs-$t
done

# Every GPU line of the kernel log since the gate's first step, without the two known benign ones.
klog() {
  local since; since=$(head -1 "$SUM" | sed -n 's/.* started \(.*\)$/\1/p')
  journalctl -k --since "$(date -d "$since" '+%F %T')" --no-pager 2>/dev/null | grep -i -E 'amdgpu|kfd|\[drm\]' \
    | grep -v -E 'init_user_pages: Failed to get user pages|SQ instruction intr detected' > "$OUT/klog.txt"
  echo "GPU lines in the kernel log since $since: $(wc -l < "$OUT/klog.txt")"
  [ ! -s "$OUT/klog.txt" ]
}
export -f klog; export SUM
step klog 120 none untimed bash -c klog
echo "A7 GATE DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
[ $FAILS = 0 ]
