#!/bin/bash
# base.sh [IMAGE] [OUT]: the correctness checks that run in the base image (rocm-gfx803:rocm6.4.4 by default), one step
# at a time, each with a kernel-log check afterwards; stops at the first GPU fault. One line per step in OUT/summary.txt,
# full logs beside it. A finished step leaves OUT/<step>.done and is skipped on a rerun, so the script resumes.
set -u
R=$REPO
W=$(cd "$(dirname "$0")/../.." && pwd)            # the worktree whose tools/ copies are tested
T=$W/tools; S=$R/workspace/scratch
IMG=${1:-rocm-gfx803:rocm6.4.4}
OUT=$(realpath -m "${2:-$R/workspace/baseline-6.4.4/base}"); mkdir -p "$OUT"
SUM=$OUT/summary.txt
. $R/container-args.sh; gfx803_gpu_args
# g ARGS...: docker run with the card, the invoking user and HOME=/tmp; a file, so timeout and bash -c can run it.
G=$OUT/g; printf '#!/bin/bash\nexec docker run --rm --label gfx803-phase0 %s -e HOME=/tmp "$@"\n' "${GFX803_ARGS[*]@Q}" > $G; chmod +x $G
vram() { awk '{printf "%d", $1/1048576}' /sys/class/drm/card1/device/mem_info_vram_used; }
faults() { journalctl -k --since "$1" --no-pager 2>/dev/null | grep -iE 'amdgpu.*(fault|timeout|reset)|ring .* timeout|VM_CONTEXT|trap true|GPU reset' ; }

# step NAME SECONDS CMD...: CMD's output goes to OUT/NAME.log; the summary gets rc, duration, VRAM before, the last line.
FAILS=0
step() {
  local name=$1 secs=$2; shift 2
  [ -e "$OUT/$name.done" ] && return 0
  local since t0 v0 rc f
  since=$(date '+%F %T'); t0=$(date +%s); v0=$(vram)
  timeout "$secs" "$@" > "$OUT/$name.log" 2>&1; rc=$?
  # a timeout kills the docker client only; the container would keep its GPU context
  docker ps -q --filter label=gfx803-phase0 | xargs -r docker rm -f >/dev/null
  f=$(faults "$since")
  if [ -n "$f" ]; then
    { echo "FAULT $name rc=$rc ($(( $(date +%s) - t0 )) s): STOPPING"; echo "$f" | tail -5; } | tee -a "$SUM"
    exit 2
  fi
  local tb ig st
  tb=$(grep -ac 'Traceback (most recent call last)' "$OUT/$name.log"); ig=$(grep -ac '^Exception ignored in' "$OUT/$name.log")
  # A traceback printed by "Exception ignored in" comes from a destructor at interpreter exit, after the work is done.
  if [ $rc = 0 ] && [ "$tb" -le "$ig" ]; then st=ok
  elif [[ " ${EXPECT_FAIL:-} " == *" $name "* ]] && [ $rc != 0 ]; then st=EXPECTED-FAIL
  else st=FAILED; FAILS=$((FAILS+1)); fi
  echo "$(date +%T) $st $name rc=$rc $(( $(date +%s) - t0 ))s vram_before=${v0}MiB :: $(grep -av '^\s*$' "$OUT/$name.log" | tail -1 | cut -c1-160)" | tee -a "$SUM"
  [ $st != FAILED ] && touch "$OUT/$name.done"
}

# With the CLR invalidate switched off the probe must stop at case 225: that failure is the proof the fix is in the
# binary. NOFREE is not implemented in tools/tc-staleness/_hip.py, so that run fails the same way.
EXPECT_FAIL="probe_rocblas_knob0 probe_rocblas_knob0_nofree"
[ -s "$SUM" ] || echo "image $IMG id $(docker images -q "$IMG") started $(date -Is)" > "$SUM"
PY="$G -v $T:/t:ro -v $OUT:/o -w /o --entrypoint python3 $IMG -u"

step rocminfo 120 $G --entrypoint bash "$IMG" -c 'rocminfo | grep -E "Name: +gfx|KERNEL_DISPATCH"; echo "agents $(rocminfo | grep -c KERNEL_DISPATCH)"'
step verify 900 $G -v "$W:/r:ro" -w /r --entrypoint python3 "$IMG" -u verify.py
step shim_alpha0 600 $PY /t/correctness-suite/pytorch/shim_alpha0_check.py
# 46 GEMM results saved as the reference of this image; compared with the October reference (fp16/eq_image.pt).
step shim_equal 900 bash -c "$PY /t/correctness-suite/pytorch/shim_equal.py /o/shim_equal.pt && \
  $G -v $OUT:/o -v $S/fp16:/ref:ro -w /o --entrypoint python3 $IMG -c \"
import torch; a=torch.load('/ref/eq_image.pt'); b=torch.load('/o/shim_equal.pt')
print(sum(torch.equal(a[k],b[k]) for k in a), 'of', len(a), 'bit-identical to fp16/eq_image.pt (2026-10-04 image)')\""
step probe_rocblas 1800 $PY /t/tc-staleness/probe_rocblas.py --max-n 64 --reps 6
step probe_rocblas_knob0 1800 $G -e CLR_GFX8_TC_INVALIDATE=0 -v "$T:/t:ro" --entrypoint python3 "$IMG" -u /t/tc-staleness/probe_rocblas.py --max-n 64 --reps 6
step probe_rocblas_knob0_nofree 1800 $G -e CLR_GFX8_TC_INVALIDATE=0 -e NOFREE=1 -v "$T:/t:ro" --entrypoint python3 "$IMG" -u /t/tc-staleness/probe_rocblas.py --max-n 64 --reps 6
for r in 1 2 3; do step linalg_check_$r 1800 $PY /t/correctness-suite/pytorch/linalg_check.py; done
step rocprim_ops_check 1800 $PY /t/correctness-suite/pytorch/rocprim_ops_check.py
step eigh_33x4 1800 $PY /t/correctness-suite/pytorch/eigh_batched_check.py 33 4 300
step eigh_31x8 1800 $PY /t/correctness-suite/pytorch/eigh_batched_check.py 31 8 40
step eigh_34x8 1800 $PY /t/correctness-suite/pytorch/eigh_batched_check.py 34 8 40
step rocsparse_csrsort 1800 $G -v "$T:/t:ro" -w /tmp --entrypoint bash "$IMG" -c \
  'hipcc -O2 --offload-arch=gfx803 /t/correctness-suite/pytorch/rocsparse_csrsort_check.cpp -lrocsparse -o cs && ./cs; echo "exit $?"'
step rocprim_merge_sort 1800 $G -v "$T:/t:ro" -w /tmp --entrypoint bash "$IMG" -c \
  'hipcc -O2 -std=c++17 --offload-arch=gfx803 /t/correctness-suite/pytorch/rocprim_merge_sort_repro.hip -o rp && ./rp; echo "exit $?"'
for c in sparse_coalesce_check softmax_smem_check torchvision_ops_check; do
  step $c 1800 $PY /t/correctness-suite/pytorch/$c.py
done
for t in fft stft rand sparse vision; do step libtest_$t 900 $PY /t/correctness-suite/pytorch/libtest.py $t; done
step miopen_bn_driver 1800 $G -v "$T/correctness-suite/miopen:/w:ro" -w /w --entrypoint bash "$IMG" /w/bn_bwd_driver.sh
step blas4 1800 $PY /t/correctness-suite/pytorch/blas4.py
# The correctness suite: built in the image against its own MIOpen, then run_all.sh over every sweep.
step suite_build 3600 $G -v "$T/correctness-suite:/suite:ro" -v "$OUT:/o" --entrypoint sh "$IMG" /suite/build.sh /o/suite-bin /opt/rocm
step suite_run 5400 $G -v "$T/correctness-suite:/suite:ro" -v "$OUT:/o" --entrypoint sh "$IMG" /suite/run_all.sh /o/suite-bin /o/suite-results
# tools/tc-staleness: the load-path probe with the invalidate on and off, the PyTorch-level probe and soak.
step tc_loadpaths 1800 $G -v "$T/tc-staleness:/t:ro" -w /tmp --entrypoint bash "$IMG" -c \
  'hipcc --offload-arch=gfx803 -O2 /t/loadpaths.hip -o lp && echo "== invalidate on" && ./lp && echo "== invalidate off" && CLR_GFX8_TC_INVALIDATE=0 ./lp; echo "exit $?"'
step tc_probe 1800 $G -v "$T/tc-staleness:/t:ro" -w /t --entrypoint python3 "$IMG" -u probe.py
step tc_soak 3600 $G -v "$T/tc-staleness:/t:ro" -w /t --entrypoint python3 "$IMG" -u soak.py
step imgvalidate 7200 env IMGVAL_DIR=$OUT/imgval REPO_DIR=$W bash $T/imgvalidate.sh "$IMG"
# PyTorch OpInfo test_compare_cpu sweeps. The test file and pytest are reused from an earlier work folder when present,
# so the run needs no download.
mkdir -p $OUT/opinfo
[ -d $OUT/opinfo/deps ] || cp -a $S/away-1025/opinfo-fix/deps $S/away-1025/opinfo-fix/src $OUT/opinfo/ 2>/dev/null
step opinfo_fp32 7200 bash $T/correctness-suite/pytorch/opinfo_compare_cpu.sh $OUT/opinfo "$IMG"
step opinfo_fp16 7200 bash $T/correctness-suite/pytorch/opinfo_compare_cpu.sh --fp16 $OUT/opinfo "$IMG"
echo "BASE DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
[ $FAILS = 0 ]
