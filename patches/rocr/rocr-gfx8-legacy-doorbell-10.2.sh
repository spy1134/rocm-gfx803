#!/bin/sh
# Apply rocr-gfx8-legacy-doorbell-10.2.patch to a rocm-systems therock-10.2 checkout and make sure
# that the apply worked. The patch file gives the reason and the change.
#
# Without it ROCR 10.2 drops every GPU whose KFD doorbell type is 0 or 1 (GFX7, GFX8: Polaris), and
# the queue code has no 32-bit legacy doorbell protocol for such a GPU.
#
# Uses patch -p1: the tree is a sparse checkout of one monorepo subdirectory, where git apply can
# report success without changing anything.
set -eu

SRC="${1:-/rocm-systems}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PATCH="$SELF_DIR/rocr-gfx8-legacy-doorbell-10.2.patch"
RT="$SRC/projects/rocr-runtime/runtime/hsa-runtime"
AGENT="$RT/core/runtime/amd_gpu_agent.cpp"
QCPP="$RT/core/runtime/amd_aql_queue.cpp"
QH="$RT/core/inc/amd_aql_queue.h"
SIG="$RT/inc/amd_hsa_signal.h"

[ -f "$PATCH" ] || { echo "FATAL: no patch file at $PATCH" >&2; exit 1; }
for f in "$AGENT" "$QCPP" "$QH" "$SIG"; do
    [ -f "$f" ] || { echo "FATAL: $f missing" >&2; exit 1; }
done

patch -p1 -d "$SRC" < "$PATCH"

grep -q '(only types 0, 1 and 2 are supported)' "$AGENT" || {
    echo "FATAL: doorbell type switch not patched in $AGENT" >&2; exit 1; }
grep -q 'volatile uint32_t\* legacy_hardware_doorbell_ptr;' "$SIG" || {
    echo "FATAL: legacy_hardware_doorbell_ptr missing from $SIG" >&2; exit 1; }
grep -q 'uint32_t doorbell_type_;' "$QH" && grep -q 'void StoreLegacyDoorbell(hsa_signal_value_t value);' "$QH" || {
    echo "FATAL: AqlQueue declarations missing from $QH" >&2; exit 1; }
grep -q 'void AqlQueue::StoreLegacyDoorbell(hsa_signal_value_t value) {' "$QCPP" || {
    echo "FATAL: StoreLegacyDoorbell definition missing from $QCPP" >&2; exit 1; }
grep -q 'Queue_write_ptr_aql = (uint64_t\*)&amd_queue_.max_legacy_doorbell_dispatch_id_plus_1;' "$QCPP" || {
    echo "FATAL: legacy write pointer not set in $QCPP" >&2; exit 1; }
grep -q 'signal_.legacy_hardware_doorbell_ptr = queue_rsrc.Queue_DoorBell;' "$QCPP" || {
    echo "FATAL: 32-bit doorbell pointer not set in $QCPP" >&2; exit 1; }
grep -q 'if (doorbell_type_ != 2) return HSA_STATUS_ERROR_INVALID_QUEUE;' "$QCPP" || {
    echo "FATAL: GetInfo doorbell id not patched in $QCPP" >&2; exit 1; }
echo "ROCR legacy doorbell patch applied and verified"
