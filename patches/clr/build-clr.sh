#!/bin/sh
# Build libamdhip64, libhiprtc and libhiprtc-builtins (CLR) from rocm-systems with the gfx8
# cache-maintenance patch and stage the three library files for the final image.
#
# The libamdhip64 in the base image never asks the command processor to invalidate the per-CU
# vector L1 on gfx803, and the firmware does not act on the AQL acquire fence scope either, so a
# kernel can read the old contents of a page that a copy kernel has just refilled.
# clr-gfx8-tc-invalidate-10.2.patch gives the reason and the change;
# clr-gfx8-tc-producers-only-10.2.patch then keeps the invalidate only where a stale line can
# exist, which takes most of its cost out of LLM decode.
#
# The three libraries come out of one build: libhiprtc carries its own copy of ROCclr, and a
# stock file left next to a rebuilt one with the same SONAME lets ldconfig pick either. CLR is
# configured the way TheRock configures it for the base image (HIP only, kpack loading on, the
# signal-based hostcall implementation), built with the image's clang against the image's ROCR,
# comgr and kpack packages. The build stops unless every staged file has the stock file name and
# SONAME, needs no library the stock file does not, and (libamdhip64) carries the patch markers.
#
# Usage: build-clr.sh prepare | build
set -eu

SRC=/rocm-systems
BUILD=/clr-build
OUT=/clr-out
CORE=/opt/rocm/core-10.2
PATCHES="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"

# The commit that tag therock-10.2 points to, and the one the base image's
# share/therock/therock_manifest.json names for rocm-systems.
ROCM_SYSTEMS_COMMIT=43fa692e568e65a1fb84f2d1c74415b042839f10

LIBS="libamdhip64 libhiprtc libhiprtc-builtins"

needed() { readelf -d "$1" | awk '/\(NEEDED\)/ {gsub(/[][]/, "", $5); print $5}' | sort; }
soname() { readelf -d "$1" | awk '/\(SONAME\)/ {gsub(/[][]/, "", $5); print $5}'; }

case "${1:-}" in
prepare)
    head=$(git -C "$SRC" rev-parse HEAD)
    [ "$head" = "$ROCM_SYSTEMS_COMMIT" ] || {
        echo "FATAL: rocm-systems is at $head, expected $ROCM_SYSTEMS_COMMIT" >&2; exit 1; }
    sh "$PATCHES/clr-gfx8-tc-invalidate-10.2.sh" "$SRC"
    sh "$PATCHES/clr-gfx8-tc-producers-only-10.2.sh" "$SRC"

    # CLR takes its patch version from the commit date of the last change under projects/clr,
    # which a shallow checkout cannot see, and its git hash from HEAD. The base image's libraries
    # and headers carry 7.17.26434-0000000. The same numbers here give the rebuilt files the
    # stock file names and make hipRuntimeGetVersion agree with the image's hip_version.h.
    ver="$CORE/share/hip/version"
    patchver=$(sed -n 's/^HIP_VERSION_PATCH=//p' "$ver")
    githash=$(sed -n 's/^HIP_VERSION_GITHASH=//p' "$ver")
    [ -n "$patchver" ] && [ "$githash" = "0000000" ] || {
        echo "FATAL: unexpected HIP version in $ver: patch '$patchver', hash '$githash'" >&2; exit 1; }
    hipver="$SRC/projects/hip/VERSION"
    [ "$(sed -n '6p' "$hipver")" = "0" ] || { echo "FATAL: unexpected patch line in $hipver" >&2; exit 1; }
    sed -i "6s/^0\$/$patchver/" "$hipver"

    cmake -S "$SRC/projects/clr" -B "$BUILD" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER=$CORE/lib/llvm/bin/clang \
        -DCMAKE_CXX_COMPILER=$CORE/lib/llvm/bin/clang++ \
        -DCMAKE_PREFIX_PATH="$CORE" \
        -DCMAKE_INSTALL_PREFIX=$CORE \
        -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
        -DCMAKE_INSTALL_RPATH='$ORIGIN/rocm_sysdeps/lib:$ORIGIN/llvm/lib:$ORIGIN/llvm/lib/x86_64-unknown-linux-gnu:$ORIGIN' \
        -DHIP_PLATFORM=amd \
        -DHIP_COMMON_DIR="$SRC/projects/hip" \
        -DCLR_BUILD_HIP=ON -DCLR_BUILD_OCL=OFF \
        -DROCM_KPACK_ENABLED=ON \
        -DUSE_NEW_HOSTCALL_IMPL=OFF \
        -DTHEROCK_FLAG_STAMP_LIBRARY_GIT_VERSIONS=OFF \
        -DHIPCC_BIN_DIR= \
        -DBUILD_TESTS=OFF
    ;;
build)
    jobs="${BUILD_PARALLEL_LEVEL:-$(nproc)}"
    nice -n 19 cmake --build "$BUILD" --target amdhip64 hiprtc hiprtc-builtins -j"$jobs"

    mkdir -p "$OUT"
    for lib in $LIBS; do
        stock="$(readlink -f "$CORE/lib/$lib.so.7")"
        built="$(find "$BUILD" -name "$lib.so.7.*" -type f | head -1)"
        [ -f "$built" ] || { echo "FATAL: no $lib.so.7.* under $BUILD" >&2; exit 1; }
        [ "$(basename "$built")" = "$(basename "$stock")" ] || {
            echo "FATAL: built $(basename "$built"), the image has $(basename "$stock")" >&2; exit 1; }
        [ "$(soname "$built")" = "$(soname "$stock")" ] || {
            echo "FATAL: SONAME $(soname "$built") differs from the stock $(soname "$stock")" >&2; exit 1; }
        needed "$built" > /tmp/needed-built
        needed "$stock" > /tmp/needed-stock
        extra=$(comm -13 /tmp/needed-stock /tmp/needed-built)
        [ -z "$extra" ] || { echo "FATAL: $lib needs $extra, the stock one does not" >&2; exit 1; }
        echo "$lib: NEEDED only in the stock library: $(comm -23 /tmp/needed-stock /tmp/needed-built | tr '\n' ' ')"
        cp "$built" "$OUT/"
        strip --strip-debug "$OUT/$(basename "$built")"
    done

    hip="$OUT/$(basename "$(readlink -f "$CORE/lib/libamdhip64.so.7")")"
    for marker in CLR_GFX8_TC_INVALIDATE CLR_GFX8_TC_RECORD_FENCE CLR_GFX8_TC_PRODUCERS_ONLY; do
        grep -a -q -F "$marker" "$hip" || { echo "FATAL: $marker is not in $hip" >&2; exit 1; }
    done
    # kpack loading must be compiled in, as in the stock library, or device code that the stock
    # math libraries keep in .kpack archives could not be found.
    needed "$hip" | grep -q -x 'librocm_kpack.so.0' || {
        echo "FATAL: $hip does not link librocm_kpack: ROCM_KPACK_ENABLED did not take" >&2; exit 1; }
    ls -l "$OUT"
    ;;
*)
    echo "usage: $0 prepare | build" >&2; exit 1 ;;
esac
