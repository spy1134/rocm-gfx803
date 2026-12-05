#!/bin/sh
# Apply the gfx8 code generation patches, the GCN scheduler patches, and the
# ockl signal patch that libamd_comgr's embedded device libraries need, to a
# ROCm/llvm-project therock-10.2 checkout, and make sure that each apply
# worked. The patch files give the reason and the change.
#
# Uses patch -p1: the checkout is sparse, and git apply reports success on a
# sparse checkout without changing anything.
#
# Usage: llvm-gfx8-codegen-10.2.sh <llvm-project dir> <dir holding ockl-gfx8-signal-returning-atomics-10.2.patch>
set -eu

SRC="${1:?llvm-project directory}"
DEVLIBS_PATCHES="${2:?device-libs patch directory}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"

T="$SRC/llvm/lib/Target/AMDGPU"
ISEL="$T/SIISelLowering.cpp"
DAG="$T/AMDGPUISelDAGToDAG.cpp"
FIXSGPR="$T/SIFixSGPRCopies.cpp"
MFI="$T/AMDGPUMachineFunctionInfo.cpp"
MFIH="$T/AMDGPUMachineFunctionInfo.h"
SIMFI="$T/SIMachineFunctionInfo.cpp"
LOWERLDS="$T/AMDGPULowerModuleLDSPass.cpp"
FOLD="$T/SIFoldOperands.cpp"
TTI="$T/AMDGPUTargetTransformInfo.cpp"
SCHED="$T/GCNSchedStrategy.cpp"
SCHEDH="$T/GCNSchedStrategy.h"
HSAQS="$SRC/amd/device-libs/ockl/src/hsaqs.cl"

for f in "$ISEL" "$DAG" "$FIXSGPR" "$MFI" "$MFIH" "$SIMFI" "$LOWERLDS" "$FOLD" "$TTI" "$SCHED" "$SCHEDH" "$HSAQS"; do
    [ -f "$f" ] || { echo "FATAL: $f is missing; the sparse checkout lacks a directory the patches touch" >&2; exit 1; }
done

apply() {
    patch -p1 -d "$SRC" < "$1"
}

apply "$DEVLIBS_PATCHES/ockl-gfx8-signal-returning-atomics-10.2.patch"
apply "$SELF_DIR/0001-amdgpu-callee-implicit-kernarg-10.2.patch"
apply "$SELF_DIR/0002-amdgpu-gfx8-flat-lds-m0-10.2.patch"
apply "$SELF_DIR/0003-amdgpu-gfx8-dynamic-lds-align-10.2.patch"
apply "$SELF_DIR/0004-amdgpu-gfx8-carry-add-sub-clamp-10.2.patch"
apply "$SELF_DIR/0005-amdgpu-gfx8-m0-preserved-across-calls-10.2.patch"
apply "$SELF_DIR/0006-amdgpu-gfx8-no-i8-slp-vf-10.2.patch"
apply "$SELF_DIR/0007-amdgpu-sched-remat-revert-spilling-region-10.2.patch"
apply "$SELF_DIR/0008-amdgpu-sched-revert-by-summed-excess-10.2.patch"
apply "$SELF_DIR/0009-amdgpu-gfx8-half-cast-cost-10.2.patch"
apply "$SELF_DIR/0010-amdgpu-gfx8-mad24-shared-sdwa-extract-10.2.patch"

[ "$(grep -c 'AF_SIGNAL(long, ' "$HSAQS")" -eq 5 ] \
    || { echo "FATAL: ockl signal patch did not apply to all five signal updates" >&2; exit 1; }
grep -q 'A callee has no kernarg segment pointer' "$ISEL" \
    || { echo "FATAL: callee implicit-kernarg patch did not apply to $ISEL" >&2; exit 1; }
grep -q 'A generic pointer can hit the LDS aperture' "$DAG" \
    || { echo "FATAL: flat-LDS M0 patch (selection hunk) did not apply to $DAG" >&2; exit 1; }
grep -q 'range-check LDS accesses against M0' "$FIXSGPR" \
    || { echo "FATAL: flat-LDS M0 patch (SIFixSGPRCopies hunk) did not apply to $FIXSGPR" >&2; exit 1; }
grep -q 'MinDynLDSAlign,' "$MFI" && grep -q 'Align MinDynLDSAlign;' "$MFIH" \
    && grep -q 'MinDynLDSAlign = Align(16);' "$SIMFI" && grep -q 'func, MinAlign);' "$LOWERLDS" \
    || { echo "FATAL: dynamic-LDS alignment patch did not apply" >&2; exit 1; }
grep -q 'The e32 form has no clamp bit' "$FOLD" \
    || { echo "FATAL: carry add/sub clamp patch did not apply to $FOLD" >&2; exit 1; }
grep -q 'restoreCallerM0(MF, \*MRI, TRI, TII);' "$FIXSGPR" \
    || { echo "FATAL: M0-preserved-across-calls patch did not apply to $FIXSGPR" >&2; exit 1; }
grep -q 'ST->getGeneration() >= AMDGPUSubtarget::GFX9)' "$TTI" \
    || { echo "FATAL: no-i8-SLP patch did not apply to $TTI" >&2; exit 1; }
grep -q 'return GCNSchedStage::shouldRevertScheduling(WavesAfter) ||' "$SCHED" \
    && ! grep -q 'return !TargetOcc && mayCauseSpilling(WavesAfter);' "$SCHED" \
    || { echo "FATAL: scheduler remat-revert patch did not apply to $SCHED" >&2; exit 1; }
grep -q '"amdgpu-sched-spill-area-revert"' "$SCHED" && grep -q 'VGPRExcessAfter > VGPRExcessBefore' "$SCHED" \
    && grep -q 'uint64_t VGPRExcessBefore = 0;' "$SCHEDH" \
    || { echo "FATAL: scheduler summed-excess patch did not apply" >&2; exit 1; }
# The rule is opt-in: on by default it makes Tensile's, rocSOLVER's and ATen's
# kernels spill more (see the patch header).
grep -A 4 '"amdgpu-sched-spill-area-revert"' "$SCHED" | grep -q 'cl::init(false)' \
    || { echo "FATAL: -amdgpu-sched-spill-area-revert is not off by default in $SCHED" >&2; exit 1; }
grep -q '"amdgpu-gfx8-half-cast-cost"' "$TTI" && grep -q 'GFX8HalfCastCost && !ST->hasVOP3PInsts()' "$TTI" \
    || { echo "FATAL: gfx8 half-cast cost patch did not apply to $TTI" >&2; exit 1; }
grep -q '"amdgpu-gfx8-mad24-shared-extract"' "$DAG" \
    && grep -q '!all_equal(N->users()))' "$DAG" \
    || { echo "FATAL: gfx8 mad24 shared-extract patch did not apply to $DAG" >&2; exit 1; }
echo "OK: ockl signal, callee implicit-kernarg, flat-LDS M0, dynamic-LDS alignment, carry add/sub clamp, M0 across calls, no-i8-SLP, scheduler remat-revert, scheduler summed-excess (opt-in), gfx8 half-cast cost and gfx8 mad24 shared-extract patches applied"
