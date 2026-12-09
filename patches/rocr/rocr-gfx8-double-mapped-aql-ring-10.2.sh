#!/bin/sh
# Apply rocr-gfx8-double-mapped-aql-ring-10.2.patch to a rocm-systems therock-10.2 checkout that
# already carries rocr-gfx8-legacy-doorbell-10.2.patch, and make sure that the apply worked. The
# patch file gives the reason and the change.
#
# Without it KFD refuses every GFX7/8 AQL queue larger than 64 packets, because it expects the ring
# mapped twice and ROCR 10.2 maps it once.
#
# Uses patch -p1: the tree is a sparse checkout of one monorepo subdirectory, where git apply can
# report success without changing anything.
set -eu

SRC="${1:-/rocm-systems}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PATCH="$SELF_DIR/rocr-gfx8-double-mapped-aql-ring-10.2.patch"
RT="$SRC/projects/rocr-runtime/runtime/hsa-runtime"
DRV="$RT/core/driver/kfd/amd_kfd_driver.cpp"
QCPP="$RT/core/runtime/amd_aql_queue.cpp"
QH="$RT/core/inc/amd_aql_queue.h"

[ -f "$PATCH" ] || { echo "FATAL: no patch file at $PATCH" >&2; exit 1; }
for f in "$DRV" "$QCPP" "$QH"; do
    [ -f "$f" ] || { echo "FATAL: $f missing" >&2; exit 1; }
done
grep -q 'void AqlQueue::StoreLegacyDoorbell' "$QCPP" || {
    echo "FATAL: apply rocr-gfx8-legacy-doorbell-10.2.patch first" >&2; exit 1; }

patch -p1 -d "$SRC" < "$PATCH"

grep -q 'kmt_alloc_flags.ui32.AQLQueueMemory =' "$DRV" || {
    echo "FATAL: AllocateDoubleMap is not passed to the thunk in $DRV" >&2; exit 1; }
grep -q 'bool ring_double_mapped_;' "$QH" || {
    echo "FATAL: ring_double_mapped_ missing from $QH" >&2; exit 1; }
grep -q '(ring_double_mapped_ ? core::MemoryRegion::AllocateDoubleMap : 0));' "$QCPP" || {
    echo "FATAL: ring allocation does not request the double map in $QCPP" >&2; exit 1; }
grep -q 'if (ring_double_mapped_) ring_buf_alloc_bytes_ \*= 2;' "$QCPP" || {
    echo "FATAL: doubled ring size not passed to KFD in $QCPP" >&2; exit 1; }
grep -q 'GFX7/8 AQL ring buffers must be double-mapped system memory' "$QCPP" || {
    echo "FATAL: device-memory ring refusal missing from $QCPP" >&2; exit 1; }
echo "ROCR double-mapped AQL ring patch applied and verified"
