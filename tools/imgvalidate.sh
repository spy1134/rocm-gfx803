#!/bin/bash
# Validate a freshly built rocm-gfx803 image.
#
#   tools/imgvalidate.sh <image-tag>
#
# First, without the card, the image's own end-state check
# (/opt/gfx803/check-image.sh, from runtime/check-image.sh: one torch, gfx803
# code objects only, every rebuilt library found once by the loader, the patch
# markers, the patched compiler and comgr). Then, on the card: the smoke test
# (verify.py), the cross-dispatch coherence probes, the rocBLAS staleness probe
# with a control arm that must reproduce the corruption, the fp16 GEMM and
# convolution sweep for the SGEMM shim's takeover routes, and the op suite.
#
# Every card step is a fresh container running one process, started as
#   $IMGVAL_STEP <seconds> docker run ...
# IMGVAL_STEP defaults to timeout; set it to a wrapper with the same calling
# convention to serialise the card with other users of it. The run stops at
# the first step that returns 75 (the wrapper did not run it) or 76 (the
# wrapper saw a GPU message in the kernel log).
#
# The probes are copied out of this repo into the work folder each run
# (IMGVAL_DIR, default workspace/imgval/), so the run tests this tree's harnesses
# and not an older copy.
set -u
IMG="${1:?image tag required}"
START="$(date '+%Y-%m-%d %H:%M:%S')"
REPO="${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
WORK="${IMGVAL_DIR:-$REPO/workspace/imgval}"
STEP="${IMGVAL_STEP:-timeout}"
D="$WORK/logs"
PROBES="$WORK/probes"

mkdir -p "$D"
rm -rf "$PROBES"
mkdir -p "$PROBES"
cp "$REPO/verify.py" "$PROBES/"
cp "$REPO"/tools/tc-staleness/{_hip,probe_rocblas,ms3,ms4,multistream2,conbrace3,xprobe2,pinnedhost,graphprobe}.py "$PROBES/"
cp "$REPO"/tools/correctness-suite/{torch_op_suite,fp16_gemm_sweep,triton_dot_probe}.py "$PROBES/"

# label=disable: on an SELinux-enforcing host the probe folder carries no
# container label, and the container would get "Permission denied" on every
# probe; relabeling with :z would rewrite the host's own labels.
GPU=(--device=/dev/kfd --device=/dev/dri --group-add video --security-opt seccomp=unconfined
     --security-opt label=disable -v "$PROBES:/probes:ro")
NAME=imgval-$$
# A timeout that ends the docker client leaves the container, and the process
# holding its GPU context, running; each step removes its container itself.
trap 'docker rm -f "$NAME" >/dev/null 2>&1' EXIT

# card SECONDS LOG [docker run options] -- ARGS...: one card step.
card() {
  local secs=$1 log=$2 opts=() rc
  shift 2
  while [ "$1" != -- ]; do opts+=("$1"); shift; done
  shift
  docker rm -f "$NAME" >/dev/null 2>&1
  $STEP "$secs" docker run --rm --name "$NAME" "${GPU[@]}" "${opts[@]}" "$IMG" "$@" > "$log" 2>&1
  rc=$?
  docker rm -f "$NAME" >/dev/null 2>&1
  if [ $rc = 75 ] || [ $rc = 76 ]; then
    echo "STOPPED: the step wrapper returned $rc for $log"
    exit $rc
  fi
  return $rc
}

# One probe, summarized on one line.
arm() { # name, seconds, script, extra docker run options...
  local name=$1 secs=$2 script=$3 rc; shift 3
  card "$secs" "$D/$name.log" -e TRIALS="${TRIALS_OVERRIDE:-60}" "$@" --entrypoint python3 -- -u "/probes/$script"
  rc=$?
  echo "--- $name rc=$rc :: $(grep -ahoE 'MS3.*|MS4.*|MS2.*|STATS.*|PINNEDHOST.*|XREADER.*|GRAPHPROBE.*|CONVPROBE.*|F16SWEEP.*|All checks passed.*|^FAIL:.*|^BAD *:.*|^PASS *:.*|NONFINITE.*' "$D/$name.log" | tail -2 | tr '\n' ' ')"
}

echo "=== image: $IMG ($(docker images -q "$IMG"))"

echo "--- end-state check of the image (no card)"
if docker run --rm --entrypoint test "$IMG" -x /opt/gfx803/check-image.sh; then
  docker run --rm --entrypoint /opt/gfx803/check-image.sh "$IMG" > "$D/check-image.log" 2>&1
  echo "check-image rc=$? :: $(grep -a '^FAIL' "$D/check-image.log" | head -5 | tr '\n' ' ')$(tail -1 "$D/check-image.log")"
else
  echo "   this image has no /opt/gfx803/check-image.sh"
fi

echo "--- provenance of the shipped libraries (no card)"
docker run --rm --entrypoint bash "$IMG" -c '
  L=$(readlink -f /opt/rocm/lib/libamdhip64.so)
  echo "  libamdhip64: $(basename "$L") $(md5sum "$L" | cut -c1-12)"
  for f in CLR_GFX8_TC_INVALIDATE CLR_GFX8_TC_RECORD_FENCE; do
    printf "  %-26s %s\n" "$f" "$(strings "$L" | grep -c "$f")"
  done
  S=/opt/rocm/lib/libgfx803_sgemm_shim_batched.so
  echo "  sgemm shim (preloaded): $(md5sum "$S" | cut -c1-12)"
  for m in "shim kernel (fp16)" gemm_strided_batched_ex GFX803_SGEMM_W2; do
    printf "  %-26s %s\n" "shim marker $m" "$(strings "$S" | grep -c "$m")"
  done'

card 300 "$D/rocminfo.log" --entrypoint bash -- -c 'rocminfo 2>/dev/null | grep -c KERNEL_DISPATCH'
K=$(grep -aoE '^[0-9]+$' "$D/rocminfo.log" | tail -1)
echo "KERNEL_DISPATCH agents: ${K:-none} (want 2)"
[ "${K:-}" = "2" ] || { echo "FATAL: card is not a dispatch agent; check that amdgpu is loaded and the card is not in a fault state."; exit 1; }

echo "--- coherence and numerics"
arm verify   1800 verify.py
arm ms3      2400 ms3.py
arm ms4      2400 ms4.py
arm ms2      2400 multistream2.py
arm conbrace 1800 conbrace3.py
arm xprobe   1800 xprobe2.py
arm pinned   1800 pinnedhost.py
arm graph    1800 graphprobe.py

# The rocBLAS probe is the one that fails with the vector-L1 invalidate off
# (the cross-stream probes stay clean either way), so it is the arm that
# proves the fix is what makes the others pass.
echo "--- rocBLAS staleness probe, invalidate on and off (off must reproduce)"
for knob in 1 0; do
  card 1800 "$D/l1-$knob.log" -e CLR_GFX8_TC_INVALIDATE=$knob --entrypoint python3 -- -u /probes/probe_rocblas.py
  echo "--- l1 invalidate=$knob rc=$? :: $(grep -aE '^WRONG|^ALL OK|PREFLIGHT' "$D/l1-$knob.log" | head -1) (want $([ $knob = 1 ] && echo 'ALL OK' || echo WRONG))"
done

# One case per process: a fault ends the process and its GPU context.
sweep() { # label, extra docker run options...
  local label=$1 pass=0 fail=0 i r; shift
  for i in $(seq 0 26); do
    card 200 "$D/$label-$i.log" "$@" --entrypoint python3 -- -u /probes/fp16_gemm_sweep.py --case "$i"
    r=$(grep -aoE '\{"i".*' "$D/$label-$i.log" | tail -1)
    case "$r" in
      *'"ok": true'*) pass=$((pass+1));;
      *)              fail=$((fail+1)); echo "   case $i FAILED: ${r:-<no output>}";;
    esac
  done
  echo "$label pass=$pass fail=$fail (want 27/0)"
}
echo "--- fp16 GEMM and conv sweep, one case per process"
sweep F16SWEEP
echo "--- control: same sweep with the shim's takeover disabled (real rocBLAS agreement)"
sweep F16SWEEP-NOSHIM -e GFX803_SGEMM_SHIM_DISABLE=1

echo "--- triton dot canary: one process per dtype, because a compiler abort kills the process"
# Nothing else in this gate compiles a triton kernel, and triton-compiled
# attention (vLLM's ROCm backend, for one) cannot run without an fp16 dot, so a
# silent triton/fdot2 regression would reach a published image otherwise.
# Missing output is the abort, not a skip.
if docker run --rm --entrypoint python3 "$IMG" -c "import triton" >/dev/null 2>&1; then
  for dt in fp16 bf16 fp32 i8; do
    card 600 "$D/triton-$dt.log" --entrypoint python3 -- /probes/triton_dot_probe.py --dtype "$dt"
    r=$(grep -aoE 'TRITONDOT .*' "$D/triton-$dt.log" | tail -1)
    case "$r" in
      *'"ok": true'*) echo "   triton dot $dt OK: $r";;
      *)              echo "   triton dot $dt FAILED: ${r:-<no output: the triton compiler aborted>}";;
    esac
  done
else
  echo "   SKIPPED: the image has no triton (torch.compile is unavailable in it)"
fi

echo "--- op suite (long)"
card 4200 "$D/opsuite.log" --entrypoint python3 -- -u /probes/torch_op_suite.py
echo "opsuite rc=$? :: $(grep -aE '^(CHECKS|BAD|NONFINITE|ERROR|PASS)' "$D/opsuite.log" | tr '\n' ' ')"

echo "--- kernel log: GPU resets or ring timeouts during this run"
# dmesg is unreadable for a non-root user where kernel.dmesg_restrict=1, and an
# empty log would count as zero resets, so a log without any kernel line is
# reported as unknown instead.
klog="$(journalctl -k --since "$START" --no-pager 2>/dev/null | grep -a ' kernel: ')"
[ -n "$klog" ] || klog="$(dmesg 2>/dev/null)"
if [ -n "$klog" ]; then
  printf '%s\n' "$klog" | grep -aicE "resetting wave|ring .* timeout|GPU recovery disabled"
else
  echo "UNKNOWN: this user can read neither journalctl -k nor dmesg"
fi
echo IMGVAL_DONE
