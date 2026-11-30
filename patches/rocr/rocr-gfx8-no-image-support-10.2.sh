#!/bin/sh
# Apply rocr-gfx8-no-image-support-10.2.patch to a rocm-systems therock-10.2 checkout that already
# carries the doorbell and ring patches, and make sure that the apply worked. The patch file gives
# the reason and the change.
#
# Without it the HSA image extension cannot start on a GFX7/8 GPU (this addrlib has no SI/CI/VI
# code), the agent still advertises images, and CLR rejects the device: HIP sees no GPU.
#
# Uses patch -p1: the tree is a sparse checkout of one monorepo subdirectory, where git apply can
# report success without changing anything.
set -eu

SRC="${1:-/rocm-systems}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PATCH="$SELF_DIR/rocr-gfx8-no-image-support-10.2.patch"
RT="$SRC/projects/rocr-runtime/runtime/hsa-runtime"
ISA="$RT/core/runtime/isa.cpp"
AGENT="$RT/core/runtime/amd_gpu_agent.cpp"
IMGRT="$RT/image/image_runtime.cpp"
IMGEXT="$RT/image/hsa_ext_image.cpp"

[ -f "$PATCH" ] || { echo "FATAL: no patch file at $PATCH" >&2; exit 1; }
for f in "$ISA" "$AGENT" "$IMGRT" "$IMGEXT"; do
    [ -f "$f" ] || { echo "FATAL: $f missing" >&2; exit 1; }
done
grep -q 'bool ring_double_mapped_;' "$RT/core/inc/amd_aql_queue.h" || {
    echo "FATAL: apply the doorbell and double-mapped ring patches first" >&2; exit 1; }

patch -p1 -d "$SRC" < "$PATCH"

grep -q 'if (GetMajorVersion() == 7 || GetMajorVersion() == 8) return false;' "$ISA" || {
    echo "FATAL: Isa::HasImageSupport not patched in $ISA" >&2; exit 1; }
grep -q 'supported_isas()\[0\]->HasImageSupport()) {' "$AGENT" || {
    echo "FATAL: images extension bit not tied to HasImageSupport in $AGENT" >&2; exit 1; }
grep -q 'Image support unavailable for GPU agent' "$IMGRT" || {
    echo "FATAL: per-agent image manager failure not handled in $IMGRT" >&2; exit 1; }
[ "$(grep -c 'if (manager == nullptr) return HSA_STATUS_ERROR_INVALID_AGENT;' "$IMGRT")" -eq 4 ] || {
    echo "FATAL: expected 4 null-manager checks in $IMGRT, found $(
        grep -c 'if (manager == nullptr) return HSA_STATUS_ERROR_INVALID_AGENT;' "$IMGRT")" >&2; exit 1; }
if grep -q 'assert(instance->image_managers_.size() != 0);' "$IMGRT"; then
    echo "FATAL: the at-least-one-manager assert is still in $IMGRT" >&2; exit 1
fi
[ "$(grep -c 'if (pitch_status != HSA_STATUS_SUCCESS) return pitch_status;' "$IMGEXT")" -eq 3 ] || {
    echo "FATAL: enforceDefaultPitch callers not patched in $IMGEXT" >&2; exit 1; }
echo "ROCR gfx8 image support patch applied and verified"
