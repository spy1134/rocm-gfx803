#!/bin/sh
# Build ockl.bc from the device libraries of llvm-project with the gfx8 signal-atomic patch and
# stage it for the final image.
#
# HSA signals live in fine-grained host memory, and gfx8 executes a no-return atomic there as a
# plain store of its operand. ockl's signal updates discard the old value, so hostcall's doorbell
# never changes and device printf and assert() hang. The patch keeps the old value on gfx8, which
# selects the returning atomic instruction.
#
# The device libraries are built standalone against the base image's own LLVM and clang (the
# CMake packages and static libraries of its llvm development package), from the llvm-project
# commit the image's compiler was built from: bitcode must match the compiler that links it.
# Only ockl.bc leaves this stage. clang links it from the installation's device-library
# directory; comgr uses its own embedded copy, which this file does not replace.
#
# Usage: build-device-libs.sh prepare | build
set -eu

SRC=/llvm-project
DL=$SRC/amd/device-libs
BUILD=/devlibs-build
OUT=/devlibs-out
LLVM=/opt/rocm/core-10.2/lib/llvm
PATCHES="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"

# The commit that tag therock-10.2 points to, and the one the image's clang reports
# ("AMD clang version 24.0.0git (llvm-project bdc35841...)").
LLVM_COMMIT=bdc35841c97ff51400273b91d7bc05c96e19c2d9

case "${1:-}" in
prepare)
    head=$(git -C "$SRC" rev-parse HEAD)
    [ "$head" = "$LLVM_COMMIT" ] || { echo "FATAL: llvm-project is at $head, expected $LLVM_COMMIT" >&2; exit 1; }
    "$LLVM/bin/clang" --version | grep -q -F "$LLVM_COMMIT" || {
        echo "FATAL: the image's clang was not built from $LLVM_COMMIT" >&2; exit 1; }
    # A sparse checkout of one monorepo subdirectory: patch -p1, since git apply reports success
    # there without changing anything.
    patch -p1 -d "$SRC" < "$PATCHES/ockl-gfx8-signal-returning-atomics-10.2.patch"
    [ "$(grep -c 'AF_SIGNAL(long, ' "$DL/ockl/src/hsaqs.cl")" -eq 5 ] || {
        echo "FATAL: ockl signal patch did not apply to all five signal updates" >&2; exit 1; }
    cmake -S "$DL" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER=$LLVM/bin/clang -DCMAKE_CXX_COMPILER=$LLVM/bin/clang++ \
        -DLLVM_DIR=$LLVM/lib/cmake/llvm -DClang_DIR=$LLVM/lib/cmake/clang
    ;;
build)
    ninja -C "$BUILD" ockl
    mkdir -p "$OUT"
    cp "$BUILD/amdgcn/bitcode/ockl.bc" "$OUT/ockl.bc"
    # The patched update keeps the atomic's result alive through an empty asm statement, which
    # survives into the bitcode as an inline-asm call with a "v" operand.
    "$LLVM/bin/llvm-dis" -o - "$OUT/ockl.bc" | grep -q 'call void asm sideeffect "", "v"' || {
        echo "FATAL: $OUT/ockl.bc lacks the signal-atomic patch" >&2; exit 1; }
    ls -l "$OUT/ockl.bc"
    ;;
*)
    echo "usage: $0 prepare | build" >&2; exit 1 ;;
esac
