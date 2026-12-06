#!/bin/sh
# Apply rocr-gfx8-sdma-blit-10.2.patch to a rocm-systems therock-10.2 checkout that already carries
# the doorbell, ring and image patches, and make sure that the apply worked. The patch file gives the
# reason and the change.
#
# Without it ROCR 10.2 creates no SDMA blit for a GFX7/8 GPU, even with HSA_ENABLE_SDMA=1: every
# host-to-device and device-to-host copy runs as a blit kernel on the compute units and cannot
# overlap computation.
#
# Uses patch -p1: the tree is a sparse checkout of one monorepo subdirectory, where git apply can
# report success without changing anything.
set -eu

SRC="${1:-/rocm-systems}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PATCH="$SELF_DIR/rocr-gfx8-sdma-blit-10.2.patch"
RT="$SRC/projects/rocr-runtime/runtime/hsa-runtime"
AGENT="$RT/core/runtime/amd_gpu_agent.cpp"
SDMA="$RT/core/runtime/amd_blit_sdma.cpp"
SDMAH="$RT/core/inc/amd_blit_sdma.h"

[ -f "$PATCH" ] || { echo "FATAL: no patch file at $PATCH" >&2; exit 1; }
for f in "$AGENT" "$SDMA" "$SDMAH"; do
    [ -f "$f" ] || { echo "FATAL: $f missing" >&2; exit 1; }
done
grep -q 'Image support unavailable for GPU agent' "$RT/image/image_runtime.cpp" || {
    echo "FATAL: apply the doorbell, ring and image support patches first" >&2; exit 1; }

patch -p1 -d "$SRC" < "$PATCH"

grep -q 'typedef BlitSdma<false, false> BlitSdmaV2V3;' "$SDMAH" && grep -q 'bool legacy_sdma_;' "$SDMAH" || {
    echo "FATAL: BlitSdmaV2V3 / legacy_sdma_ missing from $SDMAH" >&2; exit 1; }
grep -q 'sdma = new BlitSdmaV2V3();' "$AGENT" || {
    echo "FATAL: CreateBlitSdma has no GFX7/8 case in $AGENT" >&2; exit 1; }
grep -q 'legacy_sdma_ = (major < 9);' "$SDMA" || {
    echo "FATAL: legacy_sdma_ not set in Initialize in $SDMA" >&2; exit 1; }
grep -q 'uses the GFX7/8 ring protocol (32-bit wrapping offsets, ' "$SDMA" || {
    echo "FATAL: GFX7/8 ring protocol log line missing from $SDMA" >&2; exit 1; }
grep -q 'atomic::Store(reinterpret_cast<volatile uint32_t\*>(queue_doorbell_), hw_index,' "$SDMA" || {
    echo "FATAL: 32-bit doorbell store missing from $SDMA" >&2; exit 1; }
[ "$(grep -c 'legacy_sdma_ ? copy_size : copy_size - 1\|legacy_sdma_ ? fill_count : fill_count - 1' "$SDMA")" -eq 2 ] || {
    echo "FATAL: GFX7/8 copy and fill counts not patched in $SDMA" >&2; exit 1; }
[ "$(grep -c 'hw_read_index = ReadIndex();' "$SDMA")" -eq 2 ] || {
    echo "FATAL: CanWriteUpto / PendingBytes do not use ReadIndex in $SDMA" >&2; exit 1; }
echo "ROCR gfx8 SDMA blit patch applied and verified"
