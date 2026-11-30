#!/bin/sh
# Build rocSPARSE for one architecture from rocm-libraries with the image's
# compiler and stage the library file for the final image.
#
# The rocSPARSE of the base image has no gfx803 code object, neither in the
# library nor in a kpack archive, and rocsparse_create_handle fails on this
# card. Its segmented radix sort (csrsort, coosort, the adaptive csrmv) runs
# rocPRIM's stable warp sort, whose merge step subtracts with saturation from a
# 32-bit literal; built with a compiler without
# patches/llvm/0004-amdgpu-gfx8-carry-add-sub-clamp-10.2.patch the clamp is
# dropped on gfx8 and column indices move between rows. prepare stops unless the
# image's clang shows the patched code, both on the LLVM IR probes and on a HIP
# saturating subtract.
#
# Usage: build-rocsparse-10.2.sh prepare | build | stage
set -eu

SRC=/rocm-libraries
RSP=$SRC/projects/rocsparse
BUILD=/rocsparse-build
OUT=/rocsparse-out
CORE=/opt/rocm/core-10.2
ARCH="${ROCM_ARCH:-gfx803}"
PATCHES="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
ROCM_LIBRARIES_COMMIT=8faffed0f978198ccf6fcfbd57e8db6afc83f35f

soname() { readelf -d "$1" | awk '/\(SONAME\)/ {gsub(/[][]/, "", $5); print $5}'; }

case "${1:-}" in
prepare)
    head=$(git -C "$SRC" rev-parse HEAD)
    [ "$head" = "$ROCM_LIBRARIES_COMMIT" ] || {
        echo "FATAL: rocm-libraries is at $head, expected $ROCM_LIBRARIES_COMMIT" >&2; exit 1; }
    sh /patches/llvm/check-codegen-10.2.sh "$CORE/lib/llvm/bin/clang" fixed
    sh "$PATCHES/check-clang.sh" "$CORE/lib/llvm/bin/clang++"
    # hipcc as the C++ compiler: the library sources carry __global__ kernels.
    # Offload compression off, so that the fatbin check can read the bundle
    # entries. The RPATH is the stock library's.
    cmake -S "$RSP" -B "$BUILD" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DROCM_PATH=$CORE -DCMAKE_PREFIX_PATH=$CORE \
        -DCMAKE_CXX_COMPILER=$CORE/bin/hipcc \
        -DGPU_TARGETS="$ARCH" \
        -DBUILD_CLIENTS_TESTS=OFF -DBUILD_CLIENTS_BENCHMARKS=OFF -DBUILD_CLIENTS_SAMPLES=OFF \
        -DBUILD_WITH_OFFLOAD_COMPRESS=OFF \
        -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
        -DCMAKE_INSTALL_RPATH='$ORIGIN/rocm_sysdeps/lib:$ORIGIN/llvm/lib:$ORIGIN/llvm/lib/x86_64-unknown-linux-gnu:$ORIGIN'
    ;;
build)
    jobs="${BUILD_PARALLEL_LEVEL:-$(nproc)}"
    nice -n 19 cmake --build "$BUILD" -j"$jobs"
    ;;
stage)
    built="$(readlink -f "$BUILD/library/librocsparse.so")"
    stock="$(readlink -f "$CORE/lib/librocsparse.so.1")"
    [ -f "$built" ] || { echo "FATAL: no librocsparse.so under $BUILD/library" >&2; exit 1; }
    [ "${built##*/}" = "${stock##*/}" ] || {
        echo "FATAL: built ${built##*/}, the base image has ${stock##*/}" >&2; exit 1; }
    [ "$(soname "$built")" = "$(soname "$stock")" ] || {
        echo "FATAL: SONAME $(soname "$built"), stock $(soname "$stock")" >&2; exit 1; }
    objcopy -O binary --only-section=.hip_fatbin "$built" /tmp/fatbin.bin
    size=$(stat -c%s /tmp/fatbin.bin)
    [ "$size" -ge 1000000 ] || {
        echo "FATAL: .hip_fatbin is $size bytes, too small for real $ARCH device code" >&2; exit 1; }
    grep -aq "amdgcn-amd-amdhsa--$ARCH" /tmp/fatbin.bin || { echo "FATAL: no $ARCH bundle entry in the fatbin" >&2; exit 1; }
    rm -f /tmp/fatbin.bin
    mkdir -p "$OUT/lib"
    cp "$built" "$OUT/lib/"
    echo "OK: ${built##*/} is a $ARCH build ($size byte .hip_fatbin)"
    ;;
*)
    echo "usage: $0 prepare|build|stage" >&2; exit 2
    ;;
esac
