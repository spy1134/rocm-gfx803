#!/bin/sh
# Apply clr-gfx8-tc-producers-only-10.2.patch to a rocm-systems therock-10.2 checkout that already
# carries clr-gfx8-tc-invalidate-10.2.patch, and make sure that the apply worked. The patch file
# gives the reason and the change.
#
# The slot from the first patch then goes only where a line that outlives a dispatch can exist:
# behind kernels whose code has buffer, image or scalar-buffer instructions or calls (buffer loads
# through a descriptor the scan proves to be MTYPE_NC do not count), on every queue until that slot
# has retired, and after the runtime made or mapped new memory.
#
# Uses patch -p1: the tree is a sparse checkout of monorepo subdirectories, where git apply can
# report success without changing anything.
set -eu

SRC="${1:-/rocm-systems}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PATCH="$SELF_DIR/clr-gfx8-tc-producers-only-10.2.patch"
ROC="$SRC/projects/clr/rocclr/device/rocm"
FLAGS="$SRC/projects/clr/rocclr/utils/flags.hpp"

[ -f "$PATCH" ] || { echo "FATAL: no patch file at $PATCH" >&2; exit 1; }
for f in rocvirtual.cpp rocvirtual.hpp rocdevice.cpp rocdevice.hpp rocmemory.cpp rocprogram.cpp rockernel.hpp; do
    [ -f "$ROC/$f" ] || { echo "FATAL: $ROC/$f missing" >&2; exit 1; }
done
grep -q 'void VirtualGPU::writeTcFenceSlot(uint64_t index) {' "$ROC/rocvirtual.cpp" || {
    echo "FATAL: clr-gfx8-tc-invalidate-10.2.patch is not applied in $SRC" >&2; exit 1; }

patch -p1 -d "$SRC" < "$PATCH"

grep -q 'static bool Gfx8DwordMayKeepCacheLines(uint32_t w) {' "$ROC/rocprogram.cpp" || {
    echo "FATAL: code scan missing from rocprogram.cpp" >&2; exit 1; }
grep -q 'static int FunctionMayKeepCacheLines(const uint32_t\* w, size_t n' "$ROC/rocprogram.cpp" || {
    echo "FATAL: MTYPE_NC proof missing from rocprogram.cpp" >&2; exit 1; }
grep -q 'if (preds\[p\].empty()) { ok = false; break; }' "$ROC/rocprogram.cpp" || {
    echo "FATAL: the MTYPE_NC proof accepts instructions no path reaches in rocprogram.cpp" >&2; exit 1; }
grep -q 'kernel->setMayKeepCacheLines(it->second);' "$ROC/rocprogram.cpp" || {
    echo "FATAL: setKernels does not record the scan in rocprogram.cpp" >&2; exit 1; }
grep -q 'Hsa::queue_load_read_index_scacquire(tc_cover_queue_) > tc_cover_index_;' "$ROC/rocvirtual.cpp" || {
    echo "FATAL: retire test missing from rocvirtual.cpp" >&2; exit 1; }
grep -q 'tc_next_may_keep_ = gpuKernel.MayKeepCacheLines();' "$ROC/rocvirtual.cpp" || {
    echo "FATAL: kernel dispatch does not pass the scan result in rocvirtual.cpp" >&2; exit 1; }
[ "$(grep -c 'tcLeaveHwQueue(' "$ROC/rocvirtual.cpp")" -eq 4 ] || {
    echo "FATAL: expected the definition and three hardware-queue leave sites in rocvirtual.cpp" >&2; exit 1; }
[ "$(grep -c 'TcNewMemoryScope tc_new_memory(' "$ROC/rocdevice.cpp")" -eq 8 ] || {
    echo "FATAL: expected eight allocation sites with the epoch in rocdevice.cpp" >&2; exit 1; }
[ "$(grep -c 'TcNewMemoryScope tc_new_memory(' "$ROC/rocmemory.cpp")" -eq 2 ] || {
    echo "FATAL: expected the interop and IPC sites with the epoch in rocmemory.cpp" >&2; exit 1; }
grep -q 'CLR_GFX8_TC_PRODUCERS_ONLY' "$FLAGS" || {
    echo "FATAL: CLR_GFX8_TC_PRODUCERS_ONLY missing from $FLAGS" >&2; exit 1; }
echo "gfx8 slot-only-where-needed patch applied and verified (scan, MTYPE_NC proof, retire test, queue leave, epoch sites)"
