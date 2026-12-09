#!/bin/sh
# Build rocBLAS with Tensile for one architecture from rocm-libraries and stage
# the library and its Tensile files for the final image.
#
# The rocBLAS of the base image carries no gfx803 code: neither its own HIP
# kernels nor any Tensile library file for gfx803, and no kpack archive for it.
# rocBLAS still supports gfx803 in source (Tensile maps it to the r9nano logic,
# and an explicit target is accepted although the default target list omits
# it), so it is built here with the image's compiler, after
# tensile-gfx803-wgm-vgpr-clobber-10.2.sh has corrected the Tensile kernel
# writer, which generates wrong gfx803 assembly for WorkGroupMapping > 1.
# hipBLASLt has no gfx803 kernels, so rocBLAS is built without it.
#
# Device code goes through the image's clang, which must be the patched one
# (patches/llvm/): rocBLAS's own kernels and Tensile's source kernels are
# compiled by it; Tensile's assembly kernels only pass through its assembler.
# prepare stops unless the compiler shows the patched code.
#
# Usage: build-rocblas-10.2.sh prepare | build | stage
set -eu

SRC=/rocm-libraries
RB=$SRC/projects/rocblas
OUT=/rocblas-out
CORE=/opt/rocm/core-10.2
ARCH="${ROCM_ARCH:-gfx803}"
PATCHES="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"

# The commit tag therock-10.2 points to, which the base image's
# share/therock/therock_manifest.json names for rocm-libraries.
ROCM_LIBRARIES_COMMIT=8faffed0f978198ccf6fcfbd57e8db6afc83f35f

soname() { readelf -d "$1" | awk '/\(SONAME\)/ {gsub(/[][]/, "", $5); print $5}'; }

case "${1:-}" in
prepare)
    head=$(git -C "$SRC" rev-parse HEAD)
    [ "$head" = "$ROCM_LIBRARIES_COMMIT" ] || {
        echo "FATAL: rocm-libraries is at $head, expected $ROCM_LIBRARIES_COMMIT" >&2; exit 1; }
    sh /patches/llvm/check-codegen-10.2.sh "$CORE/lib/llvm/bin/clang" fixed
    sh "$PATCHES/tensile-gfx803-wgm-vgpr-clobber-10.2.sh" "$SRC"
    ;;
build)
    jobs="${BUILD_PARALLEL_LEVEL:-$(nproc)}"
    cd "$RB"
    # No -i: it would also build distribution packages. The install step of
    # the build goes to build/release/rocblas-install, which stage reads.
    # Offload compression off, so that the fatbin check below can read the
    # bundle entries. The RPATH starts with the stock library's; rmake.py
    # hands its command line to a shell, hence the escaped $ORIGIN.
    ROCM_PATH=$CORE nice -n 19 python3 ./rmake.py -a "$ARCH" -j "$jobs" \
        --no_hipblaslt --no-offload-compress --ninja \
        --cmake-darg "CMAKE_INSTALL_RPATH=\\\$ORIGIN/rocm_sysdeps/lib:\\\$ORIGIN/llvm/lib:\\\$ORIGIN/llvm/lib/x86_64-unknown-linux-gnu:\\\$ORIGIN"
    ;;
stage)
    inst="$RB/build/release/rocblas-install"
    built="$(readlink -f "$inst/lib/librocblas.so")"
    stock="$(readlink -f "$CORE/lib/librocblas.so.5")"
    [ -f "$built" ] || { echo "FATAL: no librocblas.so in $inst/lib" >&2; exit 1; }
    [ "${built##*/}" = "${stock##*/}" ] || {
        echo "FATAL: built ${built##*/}, the base image has ${stock##*/}" >&2; exit 1; }
    [ "$(soname "$built")" = "$(soname "$stock")" ] || {
        echo "FATAL: SONAME $(soname "$built"), stock $(soname "$stock")" >&2; exit 1; }

    objcopy -O binary --only-section=.hip_fatbin "$built" /tmp/fatbin.bin
    size=$(stat -c%s /tmp/fatbin.bin)
    # The failure this build exists to prevent is a library without gfx803
    # device code; a real build holds megabytes of it.
    [ "$size" -ge 1000000 ] || {
        echo "FATAL: .hip_fatbin is $size bytes, too small for real $ARCH device code" >&2; exit 1; }
    grep -aq -- "-$ARCH" /tmp/fatbin.bin || { echo "FATAL: no $ARCH bundle entry in the fatbin" >&2; exit 1; }
    rm -f /tmp/fatbin.bin

    # One directory per architecture (Tensile_SEPARATE_ARCHITECTURES), which
    # the library looks for before the flat layout of the base image.
    lib="$inst/lib/rocblas/library/$ARCH"
    n=$(find "$lib" -name "*$ARCH*" | wc -l)
    [ -f "$lib/TensileLibrary_lazy_$ARCH.dat" ] && [ "$n" -gt 2 ] || {
        echo "FATAL: no Tensile library for $ARCH in $lib ($n files)" >&2; exit 1; }
    other=$(find "$inst/lib/rocblas/library" -mindepth 1 -maxdepth 1 ! -name "$ARCH")
    [ -z "$other" ] || { echo "FATAL: Tensile files for another target: $other" >&2; exit 1; }
    # The build must have run the patched kernel writer: the Tensile that
    # Tensile's own virtualenv imports carries the fix. The solution tables
    # (.dat, msgpack) carry the WorkGroupMapping per solution; with the logic
    # unchanged they hold the mappings the gfx803 logic files of rocm-libraries
    # 8faffed0 give, WGM 2, 4 and 8 included, so a library built from rewritten
    # logic (every solution WGM 1) or from a different logic set fails here.
    venv="$RB/build/release/virtualenv/bin/python3"
    kwa=$("$venv" -c 'import Tensile.KernelWriterAssembly as k; print(k.__file__)')
    grep -q 'not globalParameters\["AsmCaps"\]\[kernel\["ISA"\]\]\["HasSMulHi"\]' "$kwa" \
        || { echo "FATAL: the Tensile that generated the kernels ($kwa) lacks the WGM VGPR clobber fix" >&2; exit 1; }
    "$venv" - "$lib" <<'PY' || { echo "FATAL: WorkGroupMapping check failed" >&2; exit 1; }
import collections, glob, sys, msgpack
wgm = collections.Counter()
def walk(o):
    if isinstance(o, dict):
        if isinstance(o.get("sizeMapping"), dict):
            wgm[o["sizeMapping"].get("workGroupMapping")] += 1
        for v in o.values():
            walk(v)
    elif isinstance(o, list):
        for v in o:
            walk(v)
for f in glob.glob(sys.argv[1] + "/*.dat"):
    walk(msgpack.unpackb(open(f, "rb").read(), strict_map_key=False))
print("WorkGroupMapping over all solutions:", dict(sorted(wgm.items())))
sys.exit(0 if dict(wgm) == {1: 191, 2: 4, 4: 17, 8: 715} else 1)
PY

    mkdir -p "$OUT/lib/rocblas/library/$ARCH"
    cp "$built" "$OUT/lib/"
    cp "$lib"/* "$OUT/lib/rocblas/library/$ARCH/"
    echo "OK: ${built##*/} ($size byte .hip_fatbin) and $n Tensile files for $ARCH staged in $OUT"
    ;;
*)
    echo "usage: $0 prepare|build|stage" >&2; exit 2
    ;;
esac
