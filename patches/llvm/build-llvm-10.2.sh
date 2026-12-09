#!/bin/sh
# Build ROCm 10.2's LLVM and libamd_comgr with the gfx8 code generation
# patches and stage the three files of the base image that contain the AMDGPU
# code generator: libLLVM.so.24.0git, which clang, lld, opt and every other
# LLVM tool of the image load; libLLVMAMDGPUCodeGen.a, which anything that
# links LLVM statically takes the code generator from; and
# libamd_comgr.so.3.5.0, which hipRTC, MIOpen's run-time kernels and PyTorch's
# jiterator compile through. comgr links LLVM statically and embeds its own
# device libraries, so it is rebuilt from the patched tree, and its embedded
# ockl.bc carries the signal patch that the image's ockl.bc has.
#
# The base image's tools are not rebuilt: they reach the code generator only
# through libLLVM.so, so the replacement has to keep the stock library's ABI.
# AMD builds it in TheRock's manylinux_2_28 image with gcc-toolset-13, whose
# libstdc++ links the C++ library functions newer than the system libstdc++
# into libLLVM.so and exports them from it; clang-24, lld and the other stock
# files import some of them from libLLVM.so. A libLLVM.so built against a newer
# libstdc++ lacks them, and those programs then fail when they first call
# one. The prepare, build, comgr and install steps therefore run in that same
# build image, with the base image's rocm_sysdeps (zlib, zstd) copied in at
# their image path, and LLVM is configured as AMD configures it (TheRock
# compiler/CMakeLists.txt and pre_hook_amd-llvm.cmake: release build without
# assertions, dynamic LLVM library, targets AMDGPU, X86 and SPIRV, the same
# version strings). comgr is a client build against this LLVM with LLVM
# linked statically, as TheRock builds it, with the SPIR-V translator at the
# commit TheRock pins. The check step runs in the base image and compares the
# files with the stock ones (check-llvm-10.2.sh).
#
# Usage: build-llvm-10.2.sh prepare | build | comgr | install   (build image)
#        build-llvm-10.2.sh check                               (base image)
set -eu

SRC=/llvm-project
BUILD=/llvm-build
CBUILD=/comgr-build
OUT=/llvm-out
SPIRV_TRANSLATOR=/spirv-llvm-translator
SPIRV_HEADERS=/spirv-headers
ROCM=/opt/rocm/core-10.2
SYSDEPS=$ROCM/lib/rocm_sysdeps
PATCHES="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"

# The llvm-project commit of tag therock-10.2, which the image's clang reports
# and the base image's therock_manifest.json names; and the commits of
# ROCm/SPIRV-LLVM-Translator and KhronosGroup/SPIRV-Headers that TheRock's
# compiler/spirv-llvm-translator submodule and its spirv-headers-tag.conf pin.
LLVM_COMMIT=bdc35841c97ff51400273b91d7bc05c96e19c2d9
SPIRV_TRANSLATOR_COMMIT=24a9abfe0af17e3d2a0b37abfc3d21bf56a3ac2d
SPIRV_HEADERS_COMMIT=575b6512579ebde466ed3dfc04e413439d14d95d

jobs() {
    jobs="${BUILD_PARALLEL_LEVEL:-auto}"
    [ "$jobs" = "auto" ] && jobs=$(nproc)
    # The large compile jobs and the final links are memory-heavy, and the
    # machine that builds this also runs other work.
    [ "$jobs" -gt 14 ] && jobs=14
    echo "$jobs"
}

case "${1:-}" in
prepare)
    for pair in "$SRC $LLVM_COMMIT" "$SPIRV_TRANSLATOR $SPIRV_TRANSLATOR_COMMIT" "$SPIRV_HEADERS $SPIRV_HEADERS_COMMIT"; do
        set -- $pair
        head=$(git -C "$1" rev-parse HEAD)
        [ "$head" = "$2" ] || { echo "FATAL: $1 is at $head, expected $2" >&2; exit 1; }
    done
    for f in libz.so libzstd.so; do
        [ -e "$SYSDEPS/lib/$f" ] || { echo "FATAL: $SYSDEPS/lib/$f is missing; copy the base image's rocm_sysdeps in first" >&2; exit 1; }
    done
    sh "$PATCHES/llvm-gfx8-codegen-10.2.sh" "$SRC" /devlibs-patches
    ;;
build)
    j=$(jobs)
    echo "LLVM build: $j parallel jobs"
    # RPATH, not RUNPATH, and the install RPATH of the shipped files: a
    # library found through its RPATH cannot be shadowed by LD_LIBRARY_PATH,
    # and the stock files rely on that.
    cmake -S "$SRC/llvm" -B "$BUILD" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release -DLLVM_ENABLE_ASSERTIONS=OFF \
        -DCMAKE_INSTALL_PREFIX="$ROCM/lib/llvm" \
        -DCMAKE_INSTALL_RPATH='$ORIGIN/../lib;$ORIGIN/../../../lib;$ORIGIN/../../rocm_sysdeps/lib' \
        -DCMAKE_EXE_LINKER_FLAGS=-Wl,--disable-new-dtags \
        -DCMAKE_SHARED_LINKER_FLAGS=-Wl,--disable-new-dtags \
        -DLLVM_ENABLE_PROJECTS="clang;lld" \
        -DLLVM_TARGETS_TO_BUILD="AMDGPU;X86;SPIRV" \
        -DLLVM_BUILD_LLVM_DYLIB=ON -DLLVM_LINK_LLVM_DYLIB=ON \
        -DLLVM_EXTERNAL_PROJECTS="device-libs;spirv-llvm-translator" \
        -DLLVM_EXTERNAL_DEVICE_LIBS_SOURCE_DIR="$SRC/amd/device-libs" \
        -DLLVM_EXTERNAL_SPIRV_LLVM_TRANSLATOR_SOURCE_DIR="$SPIRV_TRANSLATOR" \
        -DLLVM_EXTERNAL_SPIRV_HEADERS_SOURCE_DIR="$SPIRV_HEADERS" \
        -DLLVM_APPEND_VC_REV=ON \
        -DLLVM_FORCE_VC_REPOSITORY=https://github.com/ROCm/llvm-project.git \
        -DLLVM_FORCE_VC_REVISION="$LLVM_COMMIT" \
        -DPACKAGE_VENDOR=AMD \
        -DLLVM_ENABLE_ZLIB=FORCE_ON -DZLIB_INCLUDE_DIR="$SYSDEPS/include" -DZLIB_LIBRARY="$SYSDEPS/lib/libz.so" \
        -DLLVM_ENABLE_ZSTD=FORCE_ON -Dzstd_INCLUDE_DIR="$SYSDEPS/include" -Dzstd_LIBRARY="$SYSDEPS/lib/libzstd.so" \
        -DLLVM_USE_STATIC_ZSTD=OFF \
        -DLLVM_ENABLE_LIBXML2=OFF -DLLVM_ENABLE_Z3_SOLVER=OFF -DLLVM_ENABLE_LIBEDIT=OFF \
        -DLLVM_ENABLE_LIBPFM=OFF -DLLVM_ENABLE_CURL=OFF -DLLVM_ENABLE_HTTPLIB=OFF \
        -DCLANG_DEFAULT_LINKER=lld -DCLANG_DEFAULT_RTLIB=compiler-rt -DCLANG_DEFAULT_UNWINDLIB=libgcc \
        -DCLANG_ENABLE_AMDCLANG=ON -DCLANG_ENABLE_ARCMT=OFF -DCLANG_ENABLE_STATIC_ANALYZER=OFF \
        -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF \
        -DLLVM_BUILD_EXAMPLES=OFF -DBUILD_TESTING=OFF \
        -DLLVM_PARALLEL_LINK_JOBS=2
    # clang and the device libraries for comgr's embedded bitcode; llc for the
    # code generation probes; and every library comgr links statically: all of
    # LLVM's component libraries (comgr takes the whole exported list, which
    # holds a few that libLLVM.so leaves out), the clang and lld libraries and
    # the SPIR-V translator.
    llvm_libs=$(sed -n 's/^set(LLVM_AVAILABLE_LIBS \(.*\))$/\1/p' "$BUILD/lib/cmake/llvm/LLVMConfig.cmake" | tr ';' ' ')
    [ -n "$llvm_libs" ] || { echo "FATAL: no LLVM_AVAILABLE_LIBS in $BUILD/lib/cmake/llvm/LLVMConfig.cmake" >&2; exit 1; }
    nice -n 19 ninja -C "$BUILD" -j"$j" \
        LLVM clang lld llc llvm-objdump llvm-dis rocm-device-libs $llvm_libs \
        clangBasic clangDriver clangOptions clangSerialization clangFrontend clangFrontendTool \
        lldELF lldCommon LLVMSPIRVAMDLib
    ;;
comgr)
    j=$(jobs)
    # comgr embeds the device libraries built above, never the image's: point it
    # at their package file in the build tree (lib or lib64, after the build
    # host's GNUInstallDirs).
    devlibs=$(find "$BUILD/tools/device-libs" -name AMDDeviceLibsConfig.cmake)
    [ "$(echo "$devlibs" | wc -w)" -eq 1 ] || { echo "FATAL: expected one AMDDeviceLibsConfig.cmake in $BUILD/tools/device-libs, found '$devlibs'" >&2; exit 1; }
    cmake -S "$SRC/amd/comgr" -B "$CBUILD" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="$ROCM" -DCMAKE_INSTALL_LIBDIR=lib \
        -DCMAKE_INSTALL_RPATH='$ORIGIN;$ORIGIN/llvm/lib;$ORIGIN/rocm_sysdeps/lib' \
        -DCMAKE_SHARED_LINKER_FLAGS=-Wl,--disable-new-dtags \
        -DLLVM_DIR="$BUILD/lib/cmake/llvm" -DClang_DIR="$BUILD/lib/cmake/clang" \
        -DLLD_DIR="$BUILD/lib/cmake/lld" -DAMDDeviceLibs_DIR="$(dirname "$devlibs")" \
        -DCMAKE_FIND_PACKAGE_NO_SYSTEM_PACKAGE_REGISTRY=ON -DCMAKE_FIND_USE_PACKAGE_REGISTRY=OFF \
        -DLLVM_EXTERNAL_SPIRV_LLVM_TRANSLATOR_SOURCE_DIR="$SPIRV_TRANSLATOR" \
        -DZLIB_INCLUDE_DIR="$SYSDEPS/include" -DZLIB_LIBRARY="$SYSDEPS/lib/libz.so" \
        -Dzstd_INCLUDE_DIR="$SYSDEPS/include" -Dzstd_LIBRARY="$SYSDEPS/lib/libzstd.so" \
        -DCOMGR_STATIC_LLVM=ON -DBUILD_TESTING=OFF
    nice -n 19 ninja -C "$CBUILD" -j"$j" amd_comgr
    ;;
install)
    DESTDIR=/llvm-stage cmake --install "$BUILD" --component LLVM
    DESTDIR=/llvm-stage cmake --install "$BUILD" --component LLVMAMDGPUCodeGen
    DESTDIR=/llvm-stage cmake --install "$CBUILD" --component amd-comgr
    mkdir -p "$OUT"
    cp /llvm-stage$ROCM/lib/llvm/lib/libLLVM.so.24.0git /llvm-stage$ROCM/lib/llvm/lib/libLLVMAMDGPUCodeGen.a \
        /llvm-stage$ROCM/lib/libamd_comgr.so.3.5.0 "$OUT/"
    ls -l "$OUT"
    ;;
check)
    "$ROCM/lib/llvm/bin/clang" --version | grep -q -F "$LLVM_COMMIT" \
        || { echo "FATAL: the image's clang was not built from $LLVM_COMMIT" >&2; exit 1; }
    sh "$PATCHES/check-llvm-10.2.sh" "$OUT"
    ;;
*)
    echo "usage: $0 prepare | build | comgr | install | check" >&2; exit 2
    ;;
esac
