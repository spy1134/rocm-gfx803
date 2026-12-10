#!/bin/sh
# Reports, for an image, which file each rebuilt math library resolves to, whether any other copy of it exists
# in the image, whether it carries gfx803 device code, the gfx803 Tensile files, and the preloaded SGEMM shim.
# For rocSPARSE it also counts, in the gfx803 code object, the clamped subtracts (v_sub_u32_e64 ... clamp) that
# the patched compiler emits for saturating subtracts, against literal-operand subtracts without a clamp.
# Runs without the card:
#   docker run --rm -v "$PWD/tools/gate/blas:/t:ro" IMAGE sh /t/imgcheck.sh
# Exits 1 when a family has more than one regular file, gfx803 code is missing, or the shim is not preloaded.
set -eu
lib=/opt/rocm/core-10.2/lib
llvm=$lib/llvm/bin
bad=0
work=$(mktemp -d)
for so in librocblas.so.5 librocsolver.so.0 librocsparse.so.1; do
    r=$(readlink -f "$lib/$so")
    files=$(find / -xdev -type f -name "${so%%.so*}.so*" 2>/dev/null | sort)
    n=$(echo "$files" | grep -c . || true)
    echo "$so -> $r ($(stat -c %s "$r") bytes, sha256 $(sha256sum "$r" | cut -c1-16)); regular files of the family: $n"
    [ "$n" -eq 1 ] || { echo "  TWIN: $files"; bad=1; }
    objcopy -O binary --only-section=.hip_fatbin "$r" "$work/fb"
    ids=$(grep -a -o 'hip[v4]*-amdgcn-amd-amdhsa--gfx[0-9a-z]*' "$work/fb" | sort | uniq -c | tr '\n' ' ')
    echo "  .hip_fatbin $(stat -c %s "$work/fb") bytes; bundle entries: $ids"
    echo "$ids" | grep -q 'gfx803' || { echo "  NO gfx803 code object"; bad=1; }
done
t=$lib/rocblas/library/gfx803
if [ -f "$t/TensileLibrary_lazy_gfx803.dat" ]; then
    echo "Tensile for gfx803: $(ls "$t" | wc -l) files in $t"
else
    echo "NO Tensile library for gfx803 in $t"; bad=1
fi
# The linker concatenates one offload bundle per source file into .hip_fatbin; every gfx803 code object in
# them is disassembled.
r=$(readlink -f "$lib/librocsparse.so.1")
objcopy -O binary --only-section=.hip_fatbin "$r" "$work/fb"
python3 - "$work/fb" "$work" <<'PY'
import struct, sys
d = open(sys.argv[1], "rb").read()
magic = b"__CLANG_OFFLOAD_BUNDLE__"
n = 0
pos = d.find(magic)
while pos >= 0:
    (count,) = struct.unpack_from("<Q", d, pos + 24)
    q = pos + 32
    for _ in range(count):
        off, size, idlen = struct.unpack_from("<QQQ", d, q)
        ident = d[q + 24:q + 24 + idlen]
        q += 24 + idlen
        if ident.endswith(b"--gfx803"):
            open(f"{sys.argv[2]}/gfx803-{n}.co", "wb").write(d[pos + off:pos + off + size])
            n += 1
    pos = d.find(magic, pos + 1)
print(n, file=open(f"{sys.argv[2]}/count", "w"))
PY
nco=$(cat "$work/count")
if [ "$nco" -gt 0 ]; then
    for co in "$work"/gfx803-*.co; do "$llvm/llvm-objdump" -d "$co"; done > "$work/dis"
    echo "rocSPARSE: $nco gfx803 code objects; v_sub_u32_e64 ... clamp: $(grep -c 'v_sub_u32_e64 .* clamp' "$work/dis" || true);" \
         "v_subrev_u32_e32 v, vcc, <literal>: $(grep -c -E 'v_subrev_u32_e32 v[0-9]+, vcc, 0x' "$work/dis" || true)"
else
    echo "rocSPARSE: no uncompressed gfx803 code object in .hip_fatbin"; bad=1
fi
case "${LD_PRELOAD:-}" in
    *libgfx803_sgemm_shim_batched.so*) echo "LD_PRELOAD=$LD_PRELOAD" ;;
    *) echo "SHIM NOT PRELOADED (LD_PRELOAD='${LD_PRELOAD:-}')"; bad=1 ;;
esac
shim=$lib/libgfx803_sgemm_shim_batched.so
for sym in rocblas_sgemm rocblas_gemm_ex rocblas_sgemm_strided_batched rocblas_gemm_strided_batched_ex; do
    nm -D --defined-only "$shim" | grep -qw "$sym" || { echo "shim lacks $sym"; bad=1; }
done
rm -rf "$work"
exit $bad
