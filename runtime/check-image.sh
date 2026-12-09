#!/bin/bash
# check-image.sh [HIP library...]: check, without a GPU, that a finished image
# still runs on the gfx803 builds it was assembled from.
#
# The base image's build checks each rebuilt file against its build stage as it
# goes in. Every layer added afterwards, in this image or one built on it, can
# undo that without failing: a pip package that depends on torch can bring a
# generic wheel without gfx803 code, a package can ship its own copy of a ROCm
# library that the loader then finds first, an apt package can put a stock
# library back. This script checks the end state: one torch, at the pinned
# versions; every HIP code object in the Python environment and in the named
# libraries built for gfx803 only; each library the image rebuilt present
# once and found by the loader; the markers of each patch in the files that are
# loaded; the compiler and comgr still generating the patched gfx8 code; the
# Python start-up modules and the preloaded SGEMM shim in place.
#
# Libraries named on the command line (an image's own HIP extensions) must
# carry gfx803 code only and resolve every dependency, the HIP runtime to the
# image's rebuilt file.
#
# Exit status 0 when every check passes, 1 otherwise; every failure is printed.
set -u
LIB=/opt/rocm/core-10.2/lib
CHECKS=$(dirname "$(readlink -f "$0")")/checks
SP=$(/opt/venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
BUNDLER=$LIB/llvm/bin/clang-offload-bundler
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
FAILS=0
ok() { echo "ok    $*"; }
bad() { echo "FAIL  $*"; FAILS=$((FAILS + 1)); }

soname() { readelf -d "$1" 2>/dev/null | awk '/\(SONAME\)/ {gsub(/[][]/, "", $5); print $5}'; }
# The offload targets of an ELF file's HIP code objects, sorted, or nothing.
hip_targets() {
    objdump -h "$1" 2>/dev/null | grep -q '\.hip_fatbin' || return 0
    objcopy -O binary --only-section=.hip_fatbin "$1" "$TMP/fb" 2>/dev/null || { echo "unreadable"; return 0; }
    "$BUNDLER" --list --type=o --input="$TMP/fb" 2>/dev/null | grep '^hip-' | sort -u | tr '\n' ' '
}
has() { grep -a -q -F "$2" "$1"; }

find / -xdev -type f -name 'lib*.so*' 2>/dev/null | sort > "$TMP/libs"

# Libraries rebuilt for gfx803, by SONAME: the loader must find the one file of
# each family, in the ROCm library directory.
for so in libhsa-runtime64.so.1 libamdhip64.so.7 libhiprtc.so.7 libhiprtc-builtins.so.7 libamd_comgr.so.3 \
          librocblas.so.5 librocsolver.so.0 librocsparse.so.1 libMIOpen.so.1; do
    family=$(grep -F "/${so%%.so*}.so" "$TMP/libs" || true)
    n=$(printf '%s' "$family" | grep -c . || true)
    entry=$(ldconfig -p | awk -v so="$so" '$1 == so {print $NF; exit}')
    if [ "$n" -ne 1 ]; then bad "$so: $n regular files of the family: $(echo $family)"
    elif [ "$(readlink -f "$entry")" != "$family" ] || [ "${family%/*}" != "$LIB" ]; then bad "$so: loader finds '$entry', the file is $family"
    else ok "$so -> ${family##*/}"; fi
done

hsa=$(readlink -f $LIB/libhsa-runtime64.so.1)
for m in '(only types 0, 1 and 2 are supported)' 'GFX7/8 AQL ring buffers must be double-mapped system memory' \
         'Image support unavailable for GPU agent'; do
    has "$hsa" "$m" && ok "ROCR patch marker: $m" || bad "${hsa##*/} lacks the ROCR patch marker '$m'"
done
for so in libamdhip64.so.7 libhiprtc.so.7; do
    f=$(readlink -f $LIB/$so)
    for m in CLR_GFX8_TC_INVALIDATE CLR_GFX8_TC_RECORD_FENCE; do
        has "$f" "$m" && ok "$so carries $m" || bad "$so lacks the CLR patch marker $m"
    done
done
mi=$(readlink -f $LIB/libMIOpen.so.1)
for m in miopenWinogradF2x3XformIn REDUCE_PROD_WRONG_IDENTITY_PATCH BN_SPATIAL_VARIANT1_UNALIGNED_HW; do
    has "$mi" "$m" && ok "libMIOpen.so.1 carries $m" || bad "libMIOpen.so.1 lacks the MIOpen patch marker $m"
done
for so in librocblas.so.5 librocsolver.so.0 librocsparse.so.1; do
    t=$(hip_targets "$(readlink -f $LIB/$so)")
    case " $t" in *' hip-amdgcn-amd-amdhsa--gfx803 '*) ok "$so has gfx803 code" ;; *) bad "$so has no gfx803 code object ($t)" ;; esac
done
[ -f $LIB/rocblas/library/gfx803/TensileLibrary_lazy_gfx803.dat ] && ok "rocBLAS Tensile library for gfx803" \
    || bad "no rocBLAS Tensile library in $LIB/rocblas/library/gfx803"

# Device libraries and the code generator.
bc=$LIB/llvm/amdgcn/bitcode/ockl.bc
n=$(find / -xdev -type f -name ockl.bc 2>/dev/null | wc -l)
if [ "$n" -ne 1 ]; then bad "$n ockl.bc files in the image"
elif "$LIB/llvm/bin/llvm-dis" -o - "$bc" | grep -q 'call void asm sideeffect "", "v"'; then ok "ockl.bc carries the signal-atomic patch"
else bad "$bc lacks the signal-atomic patch"; fi
# The Python environment is left out: a wheel that bundles LLVM for its own JIT
# (llvmlite, for one) is not what hipcc, hipRTC or MIOpen load. The pass name
# is assembled at run time so that this script does not match itself.
# A distribution package's LLVM (libllvmNN, which Mesa's OpenGL drivers pull
# in) has its own SONAME, so nothing that links the ROCm LLVM can load it; it
# is listed and allowed.
pass=si-fold; pass=$pass-operands
carriers=""; distro=""
for f in $(grep -r -l -F --binary-files=binary "$pass" /opt /usr --exclude-dir=venv --exclude-dir=python 2>/dev/null | sort); do
    case "$(dpkg -S "$f" 2>/dev/null | cut -d: -f1)" in
        libllvm[0-9]*) distro="$distro ${f##*/}" ;;
        *) carriers="$carriers$f " ;;
    esac
done
want="$LIB/libamd_comgr.so.3.5.0 $LIB/llvm/lib/libLLVM.so.24.0git $LIB/llvm/lib/libLLVMAMDGPUCodeGen.a "
[ "$carriers" = "$want" ] && ok "the AMDGPU code generator is in the three rebuilt files only${distro:+, besides the distribution LLVM:$distro}" \
    || bad "files carrying the AMDGPU code generator: $carriers"
if sh "$CHECKS/check-codegen-10.2.sh" "$LIB/llvm/bin/clang" fixed > "$TMP/cg" 2>&1; then ok "clang generates the patched gfx8 code"
else bad "check-codegen-10.2.sh: $(tail -3 "$TMP/cg" | tr '\n' ' ')"; fi
if sh "$CHECKS/check-comgr-10.2.sh" "$LIB" fixed > "$TMP/cm" 2>&1; then ok "comgr generates the patched gfx8 code"
else bad "check-comgr-10.2.sh: $(tail -3 "$TMP/cm" | tr '\n' ' ')"; fi

# PyTorch: one install, at the pinned versions.
n=$(find / -xdev -path '*/site-packages/torch/__init__.py' 2>/dev/null | wc -l)
[ "$n" -eq 1 ] && ok "one torch package" || bad "$n torch packages in the image"
/opt/venv/bin/pip list --format=freeze 2>/dev/null | grep -E '^(torch|torchvision|torchaudio)==' | sort > "$TMP/pins"
sort /opt/pip-constraints.txt | cmp -s - "$TMP/pins" && ok "torch, torchvision, torchaudio at the pinned versions" \
    || bad "installed $(tr '\n' ' ' < "$TMP/pins")differs from /opt/pip-constraints.txt"

# Every HIP code object in the Python environment and in the named libraries:
# gfx803 only, and every dependency resolved, the ROCm ones to the files above.
check_hip_lib() {  # file, whether it must carry HIP code
    local f=$1 must=$2 t loaded so
    t=$(hip_targets "$f")
    if [ -z "$t" ]; then [ "$must" = 1 ] && bad "$f has no HIP code object"; return; fi
    case "$t" in
        'hip-amdgcn-amd-amdhsa--gfx803 ' | 'hip-amdgcn-amd-amdhsa--gfx803 host-x86_64-unknown-linux-gnu- ') ;;
        *) bad "$f has HIP code for '$t', expected gfx803 only"; return ;;
    esac
    # Extensions find libtorch through the torch package PyTorch has already
    # loaded, not through a run path of their own.
    LD_LIBRARY_PATH=$SP/torch/lib ldd "$f" > "$TMP/ldd" 2>&1
    if grep -q 'not found' "$TMP/ldd"; then bad "$f: $(grep 'not found' "$TMP/ldd" | tr -s ' \t\n' ' ')"; return; fi
    for so in libamdhip64.so.7 librocblas.so.5 libMIOpen.so.1 libhsa-runtime64.so.1; do
        loaded=$(awk -v so="$so" '$1 == so {print $3}' "$TMP/ldd")
        [ -z "$loaded" ] || [ "$(readlink -f "$loaded")" = "$(readlink -f $LIB/$so)" ] \
            || { bad "$f loads $so from $loaded"; return; }
    done
    ok "${f#"$SP"/}: gfx803 code, dependencies resolve"
}
find "$SP" -type f -name '*.so*' 2>/dev/null | sort > "$TMP/pylibs"
while read -r f; do check_hip_lib "$f" 0; done < "$TMP/pylibs"
for f in "$@"; do
    if [ -f "$f" ]; then check_hip_lib "$f" 1; else bad "$f does not exist"; fi
done

# The SGEMM shim every process preloads.
shim=${LD_PRELOAD:-}
if [ -z "$shim" ] || [ ! -f "$shim" ]; then bad "LD_PRELOAD='$shim' is not a file"
else
    missing=""
    for s in rocblas_sgemm rocblas_gemm_ex rocblas_sgemm_strided_batched rocblas_gemm_strided_batched_ex; do
        nm -D --defined-only "$shim" | grep -qw "$s" || missing="$missing $s"
    done
    [ -z "$missing" ] && ok "LD_PRELOAD shim ${shim##*/} exports its four entry points" || bad "$shim does not export$missing"
fi

# Python start-up modules (sitecustomize on PYTHONPATH).
sc=$(cd / && /opt/venv/bin/python -c 'import sitecustomize; print(sitecustomize.__file__)' 2>&1 | tail -1)
[ "$sc" = /opt/gfx803/python/sitecustomize.py ] && ok "sitecustomize from /opt/gfx803/python" \
    || bad "python loads sitecustomize from '$sc', not /opt/gfx803/python"

if [ "$FAILS" -eq 0 ]; then echo "IMAGE CHECK PASSED"; exit 0; fi
echo "IMAGE CHECK FAILED: $FAILS check(s)"
exit 1
