#!/bin/sh
# Check the rebuilt libLLVM.so.24.0git, libLLVMAMDGPUCodeGen.a and
# libamd_comgr.so.3.5.0 against the base image's own files before they
# replace them. Needs no GPU.
#
# libLLVM.so: the image's clang, lld, opt, flang, MLIR libraries and the rest
# load it by SONAME through their RPATH, so it must have the stock SONAME,
# RPATH and NEEDED list, and export every symbol any of those files imports
# from the stock one. The stock clang-24 with this library must report the
# same version and targets, and generate the patched code on the probes of
# check-codegen-10.2.sh, which the stock library must fail.
# libLLVMAMDGPUCodeGen.a: the same members as the stock archive.
# libamd_comgr.so: the same SONAME, RPATH, NEEDED list and versioned exports
# as the stock file, the stock compiler identification string, and the
# patched code on the probes of check-comgr-10.2.sh, which the stock file
# must fail.
#
# Usage: check-llvm-10.2.sh <directory holding the three files>
set -eu

NEW="${1:?directory}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
ROCM=/opt/rocm/core-10.2
LLVM=$ROCM/lib/llvm
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

fail() { echo "FATAL: $*" >&2; exit 1; }
# The stock files were linked against a glibc older than 2.34, which still had
# libdl, libpthread and librt as separate libraries; on the image's glibc they
# are empty stubs whose symbols live in libc.so.6, so a NEEDED entry for them
# is neither required nor harmful.
dyn() { readelf -d "$1" | sed -n "s/.*($2).*\[\(.*\)\]/\1/p" | grep -v -x -E 'libdl\.so\.2|libpthread\.so\.0|librt\.so\.1' | sort; }
exports() { nm -D --defined-only --with-symbol-versions "$1" | awk '{print $3}' | sed 's/@@*/@/' | sort -u; }

for f in libLLVM.so.24.0git libLLVMAMDGPUCodeGen.a libamd_comgr.so.3.5.0; do
    [ -f "$NEW/$f" ] || fail "$NEW/$f is missing"
done

# libLLVM.so.24.0git
new_llvm="$NEW/libLLVM.so.24.0git"
stock_llvm="$LLVM/lib/libLLVM.so.24.0git"
for tag in SONAME RPATH NEEDED; do
    [ "$(dyn "$new_llvm" $tag)" = "$(dyn "$stock_llvm" $tag)" ] \
        || fail "libLLVM.so.24.0git: $tag differs from the stock file: '$(dyn "$new_llvm" $tag | tr '\n' ' ')' vs '$(dyn "$stock_llvm" $tag | tr '\n' ' ')'"
done
exports "$stock_llvm" > "$WORK/stock.exp"
exports "$new_llvm" > "$WORK/new.exp"
# Every symbol that a file of the image imports and the stock libLLVM
# provides must still be provided.
: > "$WORK/imports"
for f in $(find "$ROCM" -xdev -type f \( -perm -u+x -o -name '*.so*' \) 2>/dev/null); do
    readelf -d "$f" 2>/dev/null | grep -q 'NEEDED.*\[libLLVM.so.24.0git\]' || continue
    [ "$f" = "$stock_llvm" ] && continue
    echo "$f" >> "$WORK/dependants"
    nm -D --undefined-only --with-symbol-versions "$f" | awk '{print $2}' | sed 's/@@*/@/' >> "$WORK/imports"
done
[ -s "$WORK/dependants" ] || fail "no file in the image loads libLLVM.so.24.0git; the dependant search is broken"
sort -u "$WORK/imports" | comm -12 - "$WORK/stock.exp" > "$WORK/used"
missing=$(comm -23 "$WORK/used" "$WORK/new.exp" | wc -l)
[ "$missing" -eq 0 ] || { comm -23 "$WORK/used" "$WORK/new.exp" | head -20 >&2; fail "libLLVM.so.24.0git lacks $missing symbols that files of the image import"; }
echo "libLLVM.so.24.0git: SONAME, RPATH and NEEDED as stock; exports $(wc -l < "$WORK/new.exp") symbols (stock $(wc -l < "$WORK/stock.exp")), all $(wc -l < "$WORK/used") that $(wc -l < "$WORK/dependants") files of the image import from it"

# The stock driver with the new library, laid out as in the image so that its
# RPATH ($ORIGIN/../lib) finds the new file first.
mkdir -p "$WORK/llvm/bin" "$WORK/llvm/lib"
ln -s "$ROCM/lib/rocm_sysdeps" "$WORK/rocm_sysdeps"
cp "$LLVM/bin/clang-24" "$LLVM/bin/lld" "$WORK/llvm/bin/"
cp "$LLVM/lib/libclang-cpp.so.24.0git" "$WORK/llvm/lib/"
cp "$new_llvm" "$WORK/llvm/lib/"
# Bound eagerly, a program that imports a symbol the library lacks fails at
# start instead of at the first call.
LD_BIND_NOW=1 "$WORK/llvm/bin/clang-24" --version > /dev/null || fail "the stock clang-24 does not start with the new libLLVM (LD_BIND_NOW=1)"
LD_BIND_NOW=1 "$WORK/llvm/bin/lld" -flavor gnu --version > /dev/null || fail "the stock lld does not start with the new libLLVM (LD_BIND_NOW=1)"
loaded=$(LD_DEBUG=libs "$WORK/llvm/bin/clang-24" --version 2>&1 | sed -n 's/.*calling init: \(.*libLLVM.so.24.0git\)/\1/p' | head -n 1)
[ "$loaded" = "$WORK/llvm/bin/../lib/libLLVM.so.24.0git" ] || fail "the test clang loaded '$loaded', not the new libLLVM"
want=$("$LLVM/bin/clang-24" --version | sed -n 1p)
got=$("$WORK/llvm/bin/clang-24" --version | sed -n 1p)
[ "$got" = "$want" ] || fail "clang with the new libLLVM reports '$got', stock '$want'"
[ "$("$WORK/llvm/bin/clang-24" -print-targets)" = "$("$LLVM/bin/clang-24" -print-targets)" ] \
    || fail "registered targets differ from the stock libLLVM"
sh "$SELF_DIR/check-codegen-10.2.sh" "$LLVM/bin/clang-24" stock
sh "$SELF_DIR/check-codegen-10.2.sh" "$WORK/llvm/bin/clang-24" fixed

# libLLVMAMDGPUCodeGen.a
[ "$(ar t "$NEW/libLLVMAMDGPUCodeGen.a" | sort)" = "$(ar t "$LLVM/lib/libLLVMAMDGPUCodeGen.a" | sort)" ] \
    || fail "libLLVMAMDGPUCodeGen.a has other members than the stock archive"
echo "libLLVMAMDGPUCodeGen.a: same $(ar t "$NEW/libLLVMAMDGPUCodeGen.a" | wc -l) members as stock"

# libamd_comgr.so.3.5.0
new_comgr="$NEW/libamd_comgr.so.3.5.0"
stock_comgr="$ROCM/lib/libamd_comgr.so.3.5.0"
for tag in SONAME RPATH NEEDED; do
    [ "$(dyn "$new_comgr" $tag)" = "$(dyn "$stock_comgr" $tag)" ] \
        || fail "libamd_comgr: $tag differs from the stock file: '$(dyn "$new_comgr" $tag | tr '\n' ' ')' vs '$(dyn "$stock_comgr" $tag | tr '\n' ' ')'"
done
[ "$(exports "$new_comgr")" = "$(exports "$stock_comgr")" ] || fail "libamd_comgr exports other symbols than the stock file"
grep -a -q -F "$want" "$new_comgr" || fail "libamd_comgr lacks the compiler identification '$want'"
echo "libamd_comgr.so.3.5.0: SONAME, RPATH, NEEDED and $(exports "$new_comgr" | wc -l) versioned exports as stock"
mkdir -p "$WORK/comgr"
cp "$new_comgr" "$WORK/comgr/"
ln -s "$ROCM/lib/rocm_sysdeps" "$WORK/comgr/rocm_sysdeps"
ln -s libamd_comgr.so.3.5.0 "$WORK/comgr/libamd_comgr.so.3"
sh "$SELF_DIR/check-comgr-10.2.sh" "$ROCM/lib" stock
sh "$SELF_DIR/check-comgr-10.2.sh" "$WORK/comgr" fixed

echo "OK: libLLVM.so.24.0git, libLLVMAMDGPUCodeGen.a and libamd_comgr.so.3.5.0 are fit to replace the stock files"
