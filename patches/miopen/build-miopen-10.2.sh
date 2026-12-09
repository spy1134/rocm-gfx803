#!/bin/sh
# Build MIOpen and MIOpenDriver from rocm-libraries with the image's compiler
# and stage both files for the final image.
#
# The base image's MIOpen has no gfx803 database and no gfx803 code in its
# kpack archives, but most of its kernels are compiled at run time, so it runs
# on gfx803. It is rebuilt for the fixes in this directory: the Winograd
# F(2x2,3x3) solver, which gfx803 has no other fast 3x3 path without, the
# grouped fused direct convolution that reads past its weights, the product
# reduction that always returns 0, and the batch-norm training kernels that
# read across channel planes. MIOpenDriver, built with it, gets a corrected
# batch-norm reference.
#
# Device code built here goes through the image's clang, which must be the
# patched one (patches/llvm/); prepare stops unless it shows the patched code.
# Kernels MIOpen compiles at run time go through libamd_comgr, which the image
# replaces with the patched build as well.
#
# Usage: build-miopen-10.2.sh prepare | configure | build | stage
#   prepare    check the checkout and the compiler, apply the patches
#   configure  run CMake
#   build      build the library and MIOpenDriver
#   stage      check the results and copy them to $MIOPEN_OUT
# MIOPEN_SRC, MIOPEN_BUILD and MIOPEN_OUT override the directories.
set -eu

SRC=${MIOPEN_SRC:-/rocm-libraries/projects/miopen}
BUILD=${MIOPEN_BUILD:-/miopen-build}
OUT=${MIOPEN_OUT:-/miopen-out}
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
    for p in reduce-prod-wrong-identity-10.2 conv-direct-fwd-grouped-oob-10.2 \
             bn-spatial-variant1-unaligned-hw-10.2 miopendriver-bn-reference-epsilon-10.2 \
             winograd-f2x3-hip-gfx803-10.2; do
        sh "$PATCHES/$p.sh" "$SRC"
    done
    ;;
configure)
    # The CMake defaults turn on hipBLASLt (required once on) and the vendored
    # hipconv kernels (gfx942 and newer only); neither has gfx803 code.
    # Composable Kernel and rocMLIR have no gfx8 support either. The AI
    # fallback and kernel-tuning models stay on, as in the stock library.
    # Without a toolchain file MIOpen builds standalone: it compiles with
    # amdclang++ from ROCM_PATH and fetches its header-only dependencies
    # (frugally-deep, FunctionalPlus, Eigen, nlohmann_json) at pinned hashes.
    # The RPATH is the stock library's.
    cmake -S "$SRC" -B "$BUILD" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DROCM_PATH=$CORE -DCMAKE_PREFIX_PATH=$CORE \
        -DCMAKE_INSTALL_PREFIX=$CORE \
        -DGPU_TARGETS="$ARCH" \
        -DMIOPEN_BACKEND=HIP \
        -DMIOPEN_USE_HIPBLASLT=Off \
        -DMIOPEN_USE_HIPCONV=Off \
        -DMIOPEN_USE_COMPOSABLEKERNEL=Off \
        -DMIOPEN_USE_MLIR=Off \
        -DMIOPEN_BUILD_DRIVER=On \
        -DBUILD_TESTING=Off \
        -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
        -DCMAKE_INSTALL_RPATH='$ORIGIN/rocm_sysdeps/lib:$ORIGIN/llvm/lib:$ORIGIN/llvm/lib/x86_64-unknown-linux-gnu:$ORIGIN'
    ;;
build)
    jobs="${BUILD_PARALLEL_LEVEL:-$(nproc)}"
    nice -n 19 cmake --build "$BUILD" -j"$jobs" --target MIOpen MIOpenDriver
    ;;
stage)
    built="$(readlink -f "$BUILD/lib/libMIOpen.so")"
    stock="$(readlink -f "$CORE/lib/libMIOpen.so.1")"
    driver="$BUILD/bin/MIOpenDriver"
    [ -f "$built" ] || { echo "FATAL: no libMIOpen.so under $BUILD/lib" >&2; exit 1; }
    [ -x "$driver" ] || { echo "FATAL: no MIOpenDriver under $BUILD/bin" >&2; exit 1; }
    [ "${built##*/}" = "${stock##*/}" ] || {
        echo "FATAL: built ${built##*/}, the base image has ${stock##*/}" >&2; exit 1; }
    [ "$(soname "$built")" = "$(soname "$stock")" ] || {
        echo "FATAL: SONAME $(soname "$built"), stock $(soname "$stock")" >&2; exit 1; }
    if readelf -d "$built" | grep -q 'libhipblaslt'; then
        echo "FATAL: ${built##*/} links hipBLASLt" >&2; exit 1
    fi
    # With hipconv and Composable Kernel off the library holds no device
    # code; any that a later source change brings in must be for $ARCH.
    if objdump -h "$built" | grep -q '\.hip_fatbin'; then
        objcopy -O binary --only-section=.hip_fatbin "$built" /tmp/fatbin.bin
        if [ -s /tmp/fatbin.bin ] && ! grep -aq "amdgcn-amd-amdhsa--$ARCH" /tmp/fatbin.bin; then
            echo "FATAL: the fatbin of ${built##*/} has no $ARCH bundle entry" >&2; exit 1
        fi
        rm -f /tmp/fatbin.bin
    fi
    # Run-time kernels are embedded as source; the patched ones must be there.
    for marker in miopenWinogradF2x3XformIn REDUCE_PROD_WRONG_IDENTITY_PATCH \
                  BN_SPATIAL_VARIANT1_UNALIGNED_HW; do
        grep -a -q -F "$marker" "$built" || {
            echo "FATAL: ${built##*/} does not carry $marker" >&2; exit 1; }
    done
    mkdir -p "$OUT/lib" "$OUT/bin"
    cp "$built" "$OUT/lib/"
    cp "$driver" "$OUT/bin/"
    echo "OK: ${built##*/} ($(stat -c%s "$built") bytes) and MIOpenDriver staged"
    ;;
*)
    echo "usage: $0 prepare|configure|build|stage" >&2; exit 2
    ;;
esac
