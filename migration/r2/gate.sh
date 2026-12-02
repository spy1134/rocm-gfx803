#!/bin/bash
# gate.sh [OUT] [GROUP...]: the card gate of phase R2 (migration/ROADMAP.md), run once in full on
# rocm-gfx803:rocm10.2-r2 and rocm-gfx803-comfyui:rocm10.2-r2: every check of the A1-A7 gates, the part R1 ran on
# its images and the part it left unrun. Groups, in order (default: all):
#   a6a      A6 batch a: 37 PyTorch, library and compiler checks in one container (lists/batch-a.txt)
#   a6c      SD 1.5 UNet op check (training/gfx803_unet_check.py)
#   a5       MIOpen: image check, comgr route, suite, batch-norm, fusion, conv and Winograd F2x3 (lists/reg-a5.txt)
#   a4       rocBLAS, rocSOLVER, rocSPARSE, cache-invalidate probe (lists/reg-a4.txt)
#   a3       compiler reproducers built with the image's hipcc, m0call included (lists/reg-a3.txt)
#   a2       runtime: graphs, load paths, cache crossings, hostcall, copies, queues, eviction (lists/reg-a2.txt)
#   a1       spike checks, two rounds (lists/reg-a1-r1.txt, reg-a1-r2.txt)
#   wgm      Tensile WorkGroupMapping: every runnable WGM > 1 assembly solution forced by index (fp32, fp64,
#            four transposes) without the shim, and the small-GEMM solution sweep with the shim off and on
#   opinfo   PyTorch OpInfo GPU against CPU, fp32 and fp16 (opinfo.sh)
#   a7       migration/a7/gate.sh on the ComfyUI image: kernels, verify.py, attention, UNet, SD 1.5 step, SDXL x3,
#            SDXL latent against the baseline, LoRA training cold and warm, kernel log
#   a6b      speed: conv_check16 fp16 and fp32, blas4, torch._int_mm (load <= 4 at start and end)
#   compare  no card: every check's exit code against R1's on rocm10.2-r1 (where R1 did not run it: A6's final
#            gate and regression on rocm10.2-a6), the sweep and OpInfo counts, the A7 summary; mismatches listed
#
# Every card step is one container started through workspace/gpu-step.sh (step.sh, opinfo.sh, the A7 gate), which
# serialises the card, refuses to start while workspace/gpu.hold exists, and sets the hold on a GPU message in the
# kernel log. GPU_HEAVY=1 marks the steps that keep the card busy for more than a few seconds at a time or fill
# VRAM: gpu-step.sh refuses them while a desktop session is up and workspace/gpu.noheavy exists. GPU_RISKY=1 marks
# the A2 group, whose eviction and hostcall checks have hung or faulted the card on earlier stacks: refused with
# any desktop session up. The gate stops at the first exit 75 (refused) or 76 (GPU message) and writes
# "R2 GATE STOP"; rerun it to continue: every finished step leaves a .done file and is skipped.
# Expected non-zero exits (the controls that run with the cache fix off, shim_equal's GPU-drawn inputs) are the
# reason the compare group judges exit codes against R1's instead of against 0.
set -u
H=$(cd "$(dirname "$0")" && pwd); W=$(cd "$H/../.." && pwd)
R=$REPO; S=$R/workspace/scratch/rocm10
export IMG=${IMG:-rocm-gfx803:rocm10.2-r2}
CIMG=${CIMG:-rocm-gfx803-comfyui:rocm10.2-r2}
O=$(realpath -m "${1:-$S/r2/gate}"); [ $# -gt 0 ] && shift
WHAT=${*:-a6a a6c a5 a4 a3 a2 a1 wgm opinfo a7 a6b compare}
SUM=$O/summary.txt
A6=$S/a6; A4=$S/a4; R1=$S/r1
B=$R/workspace/baseline-6.4.4/base
MODELS=$R/ComfyUI/models
mkdir -p "$O"

has() { [[ " $WHAT " == *" $1 "* ]]; }
stop() { echo "STOP: $1 rc=$2 $(date -Is)" >> "$SUM"; echo "R2 GATE STOP $(date -Is)" >> "$SUM"; exit "$2"; }
# st OUT NAME LIMIT [docker args] -- CMD: one container through step.sh; stops the gate on 75/76.
st() { "$H/step.sh" "$@"; local rc=$?; [ $rc -eq 75 ] || [ $rc -eq 76 ] && stop "$2" $rc; return 0; }
# nocard LOG CMD...: a step without the card (image checks, builds); its exit code goes to the summary.
nocard() { local log=$1; shift; "$@" > "$log" 2>&1; local rc=$?; echo "$(basename "$log" .log) rc=$rc (no card) $(date +%T)" >> "$SUM"; return $rc; }

for i in "$IMG" "$CIMG"; do docker image inspect "$i" > /dev/null 2>&1 || { echo "FATAL: no image $i" | tee -a "$SUM"; exit 1; }; done
for p in "$A6/extras/deps" "$A6/extras/sd-scripts" "$A6/pytorch/test/test_ops.py" "$A6/gate1/opinfo/deps" "$A4/venv" \
         "$B/shim_equal.pt" "$MODELS/checkpoints/SD15/v1-5-pruned-emaonly.safetensors" "$R1/gate" "$A6/gate2" "$A6/final-reg/a1"; do
  [ -e "$p" ] || { echo "FATAL: input $p is missing" | tee -a "$SUM"; exit 1; }
done
echo "r2 gate $(date -Is): $IMG $(docker image inspect --format '{{.Id}}' "$IMG"), $CIMG $(docker image inspect --format '{{.Id}}' "$CIMG"), worktree $(git -C "$W" rev-parse --short HEAD): $WHAT" >> "$SUM"

M=(-v "$W:/r:ro" -v "$A6/extras:/x:ro" -v "$B:/base:ro" -e MIOPEN_USER_DB_PATH=/tmp/miodb -e MIOPEN_CUSTOM_CACHE_DIR=/tmp/miocache)
if has a6a; then
  GPU_HEAVY=1 st $O/a6 batch-a 14400 "${M[@]}" -v "$O/a6:/out" -v "$H:/g:ro" -v "$A6/extras/sd-scripts:/opt/sd-scripts:ro" \
    -v "$MODELS:/models:ro" -- bash /g/batch-in.sh /g/lists/batch-a.txt
fi
if has a6c; then
  GPU_HEAVY=1 st $O/a6 unet_check 3600 "${M[@]}" -v "$O/a6:/out" -v "$A6/extras/sd-scripts:/opt/sd-scripts:ro" \
    -v "$MODELS:/models:ro" -e PYTHONPATH=/x/deps -- \
    python3 -u /r/training/gfx803_unet_check.py --ckpt /models/checkpoints/SD15/v1-5-pruned-emaonly.safetensors
fi
if has a5; then
  mkdir -p $O/a5/t
  nocard $O/a5/imgcheck.log docker run --rm --name r2-a5-imgcheck -v "$W/tools/a5-miopen:/t:ro" "$IMG" sh /t/imgcheck.sh
  [ -x $O/a5/t/bin/fusion_grouped ] || nocard $O/a5/build.log docker run --rm --name r2-a5-build --user "$(id -u):$(id -g)" \
      -e HOME=/tmp -v "$W:/r:ro" -v "$O/a5/t:/o" "$IMG" sh /r/tools/a5-miopen/build.sh /o || stop a5-build 1
  GPU_HEAVY=1 st $O/a5 group-a5 30000 -v "$W:/r:ro" -v "$O/a5/t:/t:ro" -v "$O/a5:/out" -v "$H:/g:ro" \
    -e MIOPEN_USER_DB_PATH=/tmp/db -e MIOPEN_CUSTOM_CACHE_DIR=/tmp/cache -- bash /g/batch-in.sh /g/lists/reg-a5.txt
fi
mkdir -p $O/bin
build_bins() {
  [ -x $O/bin/csrsort_check ] && [ -x $O/bin/smallgemm ] && [ -x $O/bin/wgmsweep ] && return 0
  nocard $O/bin/build.log docker run --rm --name r2-bins-build --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$W:/w:ro" \
    -v "$O/bin:/out" "$IMG" sh -c '
      set -e
      hipcc -O2 -Wno-deprecated-declarations --offload-arch=gfx803 /w/tools/a4-blas/smallgemm.cpp -lrocblas -o /out/smallgemm
      hipcc -O2 --offload-arch=gfx803 /w/tools/correctness-suite/pytorch/rocsparse_csrsort_check.cpp -lrocsparse -o /out/csrsort_check
      hipcc -O2 --offload-arch=gfx803 /w/tools/a4-blas/wgmsweep.cpp -lrocblas -o /out/wgmsweep' || stop bins-build 1
}
if has a4; then
  build_bins
  mkdir -p $O/a4
  nocard $O/a4/imgcheck.log docker run --rm --name r2-a4-imgcheck -v "$W/tools/a2-runtime:/a2:ro" "$IMG" sh /a2/imgcheck.sh
  nocard $O/a4/imgcheck-math.log docker run --rm --name r2-a4-imgcheck-math -v "$W/tools/a4-blas:/t:ro" "$IMG" sh /t/imgcheck.sh
  st $O/a4 group-a4 9000 -v "$W/tools/a4-blas:/t:ro" -v "$A4/venv:/venv:ro" -v "$O/bin:/b:ro" -v "$W/tools/tc-staleness:/tcs:ro" \
    -v "$O/a4:/out" -v "$H:/g:ro" -- bash /g/batch-in.sh /g/lists/reg-a4.txt
fi
if has a3; then
  mkdir -p $O/a3
  [ -x $O/a3/bin/m0call ] || nocard $O/a3/build-a3.log "$W/tools/a3-compiler/build.sh" "$IMG" $O/a3 || stop a3-build 1
  st $O/a3 group-a3 1800 -v "$O/a3:/out" -v "$H:/g:ro" -- bash /g/batch-in.sh /g/lists/reg-a3.txt
fi
if has a2; then
  mkdir -p $O/a2/bin
  [ -x $O/a2/bin/loadpaths ] || nocard $O/a2/build-a2.log docker run --rm --name r2-a2-build --user "$(id -u):$(id -g)" -e HOME=/tmp \
      -v "$W/tools/a2-runtime:/a2:ro" -v "$W/tools/tc-staleness:/tc:ro" -v "$O/a2:/out" "$IMG" sh -c '
      set -e
      for f in /a2/*.hip; do n=$(basename "$f" .hip); hipcc --offload-arch=gfx803 -O2 "$f" -o "/out/bin/$n" -ldl -lhiprtc; done
      hipcc --offload-arch=gfx803 -O2 /tc/loadpaths.hip -o /out/bin/loadpaths' || stop a2-build 1
  GPU_RISKY=1 st $O/a2 group-a2 7200 -v "$O/a2:/out" -v "$H:/g:ro" --pid=host -- bash /g/batch-in.sh /g/lists/reg-a2.txt
fi
if has a1; then
  mkdir -p $O/a1
  [ -x $O/a1/bin/vadd ] || nocard $O/a1/build-a1.log docker run --rm --name r2-a1-build --user "$(id -u):$(id -g)" -e HOME=/tmp \
      -v "$W/tools/a1-spike:/spike:ro" -v "$O/a1:/out" "$IMG" sh /spike/spike.sh build /out/bin || stop a1-build 1
  for r in 1 2; do
    st $O/a1 group-a1-r$r 2400 -v "$W/tools/a1-spike:/spike:ro" -v "$O/a1:/out" -v "$H:/g:ro" -- bash /g/batch-in.sh /g/lists/reg-a1-r$r.txt
  done
fi
if has wgm; then
  build_bins
  WG=(-v "$O/bin:/b:ro" -v "$W/tools/a4-blas:/t:ro" -e WGMSWEEP_EXTRA=/t/wgm-solutions-gfx803.txt -e WGMSWEEP_ONLY=1 -e WGMSWEEP_ATOMICS=1)
  for t in s d; do
    GPU_HEAVY=1 st $O/wgm sweep-$t 3000 "${WG[@]}" -- env -u LD_PRELOAD /b/wgmsweep 3 $t NN,NT,TN,TT
  done
  GPU_HEAVY=1 st $O/wgm smallgemm-noshim 900 -v "$O/bin:/b:ro" -- env -u LD_PRELOAD /b/smallgemm 3
  GPU_HEAVY=1 st $O/wgm smallgemm-shim 900 -v "$O/bin:/b:ro" -- /b/smallgemm 3
fi
if has opinfo; then
  for v in fp32 fp16; do
    [ -e $O/opinfo-$v.done ] && continue
    l0=$(cut -d' ' -f1 /proc/loadavg); t0=$(date +%s)
    GPU_HEAVY=1 bash "$H/opinfo.sh" $v $O/opinfo "$IMG" > $O/opinfo-$v.log 2>&1; rc=$?
    echo "opinfo-$v rc=$rc ($(( $(date +%s) - t0 )) s) load $l0 -> $(cut -d' ' -f1 /proc/loadavg) $(date +%T)" >> "$SUM"
    [ $rc -eq 75 ] || [ $rc -eq 76 ] && stop opinfo-$v $rc
    [ $v = fp32 ] && cp $O/opinfo/out/results.txt $O/opinfo-fp32-results.txt
    [ $v = fp16 ] && cp $O/opinfo/out/fp16.txt $O/opinfo-fp16-results.txt
    touch $O/opinfo-$v.done
  done
fi
if has a7; then
  COMFY_NAME=r2-comfy bash "$W/migration/a7/gate.sh" "$CIMG" $O/a7 > $O/a7.out 2>&1; rc=$?
  echo "a7 gate rc=$rc: $(tail -1 $O/a7/summary.txt) $(date +%T)" >> "$SUM"
  [ $rc -eq 75 ] || [ $rc -eq 76 ] && stop a7 $rc
fi
if has a6b; then
  SPEED=1 GPU_HEAVY=1 st $O/a6 conv16-fp16 1800 "${M[@]}" -v "$O/a6:/out" -- python3 -u /r/tools/correctness-suite/pytorch/conv_check16.py r2 fp16
  SPEED=1 GPU_HEAVY=1 st $O/a6 conv16-fp32 1800 "${M[@]}" -v "$O/a6:/out" -- python3 -u /r/tools/correctness-suite/pytorch/conv_check16.py r2 fp32
  SPEED=1 GPU_HEAVY=1 st $O/a6 blas4 900 "${M[@]}" -v "$O/a6:/out" -- python3 -u /r/tools/correctness-suite/pytorch/blas4.py
  SPEED=1 GPU_HEAVY=1 st $O/a6 int_mm-speed 600 "${M[@]}" -v "$O/a6:/out" -- python3 -u /r/tools/a6-pytorch/int_mm.py
fi
if has compare; then
  # rcdiff DIR REFDIRS [SED]: each check's exit code in DIR against the one in the first of the colon-separated
  # REFDIRS that has it (names mapped through SED).
  rcdiff() {
    local d=$1 refs=$2 map=${3:-} f n rn a b r
    for f in "$d"/*.rc; do
      [ -e "$f" ] || continue
      n=$(basename "$f" .rc); rn=$n; [ -n "$map" ] && rn=$(echo "$n" | sed "$map")
      a=$(cat "$f"); b=none
      for r in ${refs//:/ }; do [ -e "$r/$rn.rc" ] && { b=$(cat "$r/$rn.rc"); break; }; done
      [ "$a" = "$b" ] || echo "  $(basename "$d")/$n rc=$a, reference $b"
    done
  }
  {
    echo "compare $(date -Is): exit codes that differ from the reference run"
    rcdiff $O/a6 $R1/gate:$A6/gate2
    rcdiff $O/a5 $R1/reg/a5
    rcdiff $O/a4 $R1/reg/a4
    rcdiff $O/a3 $R1/reg/a3
    rcdiff $O/a2 $R1/reg/a2reg
    rcdiff $O/a1 $A6/final-reg/a1 's/^a1r\([12]\)-/r\1-/'
    for t in s d; do
      f=$O/wgm/sweep-$t.log
      [ -e "$f" ] && echo "  wgm sweep-$t: $(grep -c ',clean,' "$f") clean, $(grep -c ',broken,' "$f") broken, $(grep -c 'WGMSWEEP DONE' "$f") DONE line"
    done
    for f in $O/wgm/smallgemm-*.log; do [ -e "$f" ] && echo "  wgm $(basename "$f" .log): $(grep -a '^smallgemm:' "$f")"; done
    for v in fp32 fp16; do
      f=$O/opinfo-$v-results.txt
      [ -e "$f" ] && echo "  opinfo $v: $(awk '{print $3}' "$f" | sort | uniq -c | tr -s ' ' | tr '\n' ',')"
    done
    [ -e $O/a7/summary.txt ] && echo "  a7: $(grep -c ' ok ' $O/a7/summary.txt) ok, $(grep -c ' FAILED ' $O/a7/summary.txt) FAILED: $(tail -1 $O/a7/summary.txt)"
  } >> "$SUM"
fi
echo "R2 GATE DONE $(date -Is)" >> "$SUM"
