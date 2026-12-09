#!/bin/sh
# Apply rocr-paged-host-mem-private-10.2.patch to a rocm-systems therock-10.2 checkout that already
# carries the doorbell, ring, image and SDMA patches, and make sure that the apply worked. The patch
# file gives the reason and the change.
#
# Without it libhsakmt maps hipHostMalloc memory as shared anonymous memory, which a host with the
# default shmem_enabled=never backs with 4 KiB pages; memory compaction moves those pages, and every
# move evicts the process's GPU queues until the whole buffer is faulted in again (about a second
# for a buffer of tens of GB).
#
# Uses patch -p1: the tree is a sparse checkout of one monorepo subdirectory, where git apply can
# report success without changing anything.
set -eu

SRC="${1:-/rocm-systems}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PATCH="$SELF_DIR/rocr-paged-host-mem-private-10.2.patch"
FMM="$SRC/projects/rocr-runtime/libhsakmt/src/fmm.c"
SDMA="$SRC/projects/rocr-runtime/runtime/hsa-runtime/core/runtime/amd_blit_sdma.cpp"

[ -f "$PATCH" ] || { echo "FATAL: no patch file at $PATCH" >&2; exit 1; }
[ -f "$FMM" ] || { echo "FATAL: $FMM missing" >&2; exit 1; }
grep -q 'uses the GFX7/8 ring protocol (32-bit wrapping offsets, ' "$SDMA" || {
    echo "FATAL: apply the doorbell, ring, image support and SDMA blit patches first" >&2; exit 1; }

patch -p1 -d "$SRC" < "$PATCH"

grep -q 'static bool shared_anon_thp_possible(void)' "$FMM" || {
    echo "FATAL: shared_anon_thp_possible missing from $FMM" >&2; exit 1; }
grep -q 'pagedShared = getenv("HSA_PAGED_MEM_SHARED");' "$FMM" || {
    echo "FATAL: HSA_PAGED_MEM_SHARED not read in $FMM" >&2; exit 1; }
grep -q '(use_userptr && !fmm_ctx->svm.paged_mem_shared ?' "$FMM" || {
    echo "FATAL: paged memory mmap flags not patched in $FMM" >&2; exit 1; }
[ "$(grep -c 'MAP_ANONYMOUS | MAP_SHARED | MAP_FIXED, -1, 0)' "$FMM")" -eq 0 ] || {
    echo "FATAL: an unconditional MAP_SHARED paged mapping is left in $FMM" >&2; exit 1; }
echo "ROCR paged host memory patch applied and verified"
