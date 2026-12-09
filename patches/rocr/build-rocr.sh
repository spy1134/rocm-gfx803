#!/bin/sh
# Build libhsa-runtime64 (ROCR-Runtime, with libhsakmt linked in) from rocm-systems with the gfx8
# patches and stage the library file for the final image.
#
# The base image's ROCR drops gfx803 at discovery, cannot create a gfx803 queue larger than 64
# packets, advertises images on gfx803 that its image code cannot serve, which keeps HIP from
# opening the card, and has no SDMA blit for gfx803, so every host copy runs as a kernel on the
# compute units. Its libhsakmt also maps pinned host memory as shared anonymous memory, whose 4 KiB
# pages compaction keeps moving, and each move stalls the GPU for as long as the whole buffer takes
# to fault in again. rocr-gfx8-legacy-doorbell-10.2.patch, rocr-gfx8-double-mapped-aql-ring-10.2.patch,
# rocr-gfx8-no-image-support-10.2.patch, rocr-gfx8-sdma-blit-10.2.patch and
# rocr-paged-host-mem-private-10.2.patch give the reasons. Only libhsa-runtime64 leaves this stage.
#
# The library is linked against the base image's bundled system libraries (rocm_sysdeps) and
# built with the image's clang, as the stock one is, so that it needs nothing the stock file does
# not; the build stops if its file name or SONAME differ from the stock file's, or if it needs a
# library the stock file does not.
#
# Usage: build-rocr.sh prepare | build
set -eu

SRC=/rocm-systems
BUILD=/rocr-build
OUT=/rocr-out
CORE=/opt/rocm/core-10.2
SYSDEPS=$CORE/lib/rocm_sysdeps
PATCHES="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"

# The commit that tag therock-10.2 points to, and the one the base image's
# share/therock/therock_manifest.json names for rocm-systems.
ROCM_SYSTEMS_COMMIT=43fa692e568e65a1fb84f2d1c74415b042839f10

# Strings that only the patched sources put into the compiled library.
MARKER_DOORBELL='(only types 0, 1 and 2 are supported)'
MARKER_RING='GFX7/8 AQL ring buffers must be double-mapped system memory'
MARKER_IMAGE='Image support unavailable for GPU agent'
MARKER_SDMA='uses the GFX7/8 ring protocol (32-bit wrapping offsets, '
MARKER_HOSTMEM='HSA_PAGED_MEM_SHARED'

needed() { readelf -d "$1" | awk '/\(NEEDED\)/ {gsub(/[][]/, "", $5); print $5}' | sort; }
soname() { readelf -d "$1" | awk '/\(SONAME\)/ {gsub(/[][]/, "", $5); print $5}'; }

case "${1:-}" in
prepare)
    head=$(git -C "$SRC" rev-parse HEAD)
    [ "$head" = "$ROCM_SYSTEMS_COMMIT" ] || {
        echo "FATAL: rocm-systems is at $head, expected $ROCM_SYSTEMS_COMMIT" >&2; exit 1; }
    sh "$PATCHES/rocr-gfx8-legacy-doorbell-10.2.sh" "$SRC"
    sh "$PATCHES/rocr-gfx8-double-mapped-aql-ring-10.2.sh" "$SRC"
    sh "$PATCHES/rocr-gfx8-no-image-support-10.2.sh" "$SRC"
    sh "$PATCHES/rocr-gfx8-sdma-blit-10.2.sh" "$SRC"
    sh "$PATCHES/rocr-paged-host-mem-private-10.2.sh" "$SRC"
    PKG_CONFIG_PATH="$SYSDEPS/lib/pkgconfig" cmake -S "$SRC/projects/rocr-runtime" -B "$BUILD" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=ON \
        -DCMAKE_C_COMPILER=$CORE/lib/llvm/bin/clang \
        -DCMAKE_CXX_COMPILER=$CORE/lib/llvm/bin/clang++ \
        -DCMAKE_PREFIX_PATH="$CORE;$SYSDEPS" \
        -DCMAKE_INSTALL_PREFIX=$CORE \
        -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
        -DCMAKE_INSTALL_RPATH='$ORIGIN:$ORIGIN/rocm_sysdeps/lib'
    ;;
build)
    jobs="${BUILD_PARALLEL_LEVEL:-$(nproc)}"
    nice -n 19 cmake --build "$BUILD" --target hsa-runtime64 -j"$jobs"

    stock="$(readlink -f $CORE/lib/libhsa-runtime64.so.1)"
    built="$(find "$BUILD" -name 'libhsa-runtime64.so.*' -type f | head -1)"
    [ -f "$built" ] || { echo "FATAL: no libhsa-runtime64.so.* under $BUILD" >&2; exit 1; }
    [ "$(basename "$built")" = "$(basename "$stock")" ] || {
        echo "FATAL: built $(basename "$built"), the image has $(basename "$stock")" >&2; exit 1; }
    [ "$(soname "$built")" = "$(soname "$stock")" ] || {
        echo "FATAL: SONAME $(soname "$built") differs from the stock $(soname "$stock")" >&2; exit 1; }
    # The stock file is built against an older glibc and also lists libdl, libpthread and librt,
    # which newer glibc folds into libc. Fewer entries are fine; a new one is not.
    needed "$built" > /tmp/needed-built
    needed "$stock" > /tmp/needed-stock
    extra=$(comm -13 /tmp/needed-stock /tmp/needed-built)
    [ -z "$extra" ] || { echo "FATAL: the built library needs $extra, the stock one does not" >&2; exit 1; }
    echo "NEEDED only in the stock library: $(comm -23 /tmp/needed-stock /tmp/needed-built | tr '\n' ' ')"
    grep -a -q -F "$MARKER_DOORBELL" "$built" || {
        echo "FATAL: doorbell patch marker missing from $built" >&2; exit 1; }
    grep -a -q -F "$MARKER_RING" "$built" || {
        echo "FATAL: ring patch marker missing from $built" >&2; exit 1; }
    grep -a -q -F "$MARKER_IMAGE" "$built" || {
        echo "FATAL: image support patch marker missing from $built" >&2; exit 1; }
    grep -a -q -F "$MARKER_SDMA" "$built" || {
        echo "FATAL: SDMA blit patch marker missing from $built" >&2; exit 1; }
    grep -a -q -F "$MARKER_HOSTMEM" "$built" || {
        echo "FATAL: paged host memory patch marker missing from $built" >&2; exit 1; }

    mkdir -p "$OUT"
    cp "$built" "$OUT/"
    echo "staged $OUT/$(basename "$built")"
    ;;
*)
    echo "usage: $0 prepare | build" >&2; exit 1 ;;
esac
