#!/bin/bash
# Shows that a kernel MIOpen compiles at run time goes through the image's patched libamd_comgr:
# runs comgr_route (built by build.sh) with an empty kernel cache, lists the compiler libraries it
# mapped with their sha256, then compiles the probes of patches/llvm/check-comgr-10.2.sh with the
# libamd_comgr that was mapped.
#
#   comgr_route.sh BINDIR
#
# Exit code 0 only if the kernel was built, exactly one libamd_comgr was mapped, it is the file the
# image's SONAME link resolves to, and the probes show the patched code.
set -u
BIN=${1:?directory holding comgr_route}
HERE="$(cd "$(dirname "$0")" && pwd)"
LIB=/opt/rocm/core-10.2/lib
cache=$(mktemp -d); db=$(mktemp -d)
out=$(MIOPEN_CUSTOM_CACHE_DIR=$cache MIOPEN_USER_DB_PATH=$db MIOPEN_LOG_LEVEL=6 "$BIN/comgr_route" 2>&1); rc=$?
grep -E '^(batch-norm|mapped)' <<< "$out"
echo "kernel builds logged: $(grep -c -iE 'hiprtc|comgr' <<< "$out")"
grep -iE 'Build.*(hiprtc|comgr)|hiprtc.*Build' <<< "$out" | head -3
ok=1
[ "$rc" -eq 0 ] || { echo "FAIL: comgr_route exited $rc"; ok=0; }
mapfile -t comgr < <(grep '^mapped .*libamd_comgr' <<< "$out" | sed 's/^mapped //')
[ "${#comgr[@]}" -eq 1 ] || { echo "FAIL: ${#comgr[@]} libamd_comgr files mapped"; ok=0; }
expected=$(readlink -f "$LIB/libamd_comgr.so.3")
for f in $(grep '^mapped ' <<< "$out" | sed 's/^mapped //'); do sha256sum "$f"; done
if [ "${#comgr[@]}" -eq 1 ]; then
    [ "$(readlink -f "${comgr[0]}")" = "$expected" ] || { echo "FAIL: mapped ${comgr[0]}, the image has $expected"; ok=0; }
    # The probes link libamd_comgr.so.3 from the mapped file's directory, which the check above
    # proved resolves to the mapped file.
    sh "$HERE/../../../patches/llvm/check-comgr-10.2.sh" "$(dirname "${comgr[0]}")" fixed || { echo "FAIL: comgr probes"; ok=0; }
fi
[ "$ok" -eq 1 ] && echo "PASS: MIOpen's run-time compile used $expected" || echo "FAIL"
[ "$ok" -eq 1 ]
