#!/bin/sh
# Reports, for an image, which file each rebuilt runtime library and ockl.bc resolves to, and
# whether any other copy of it exists anywhere in the image (a stock twin that ldconfig or an
# $ORIGIN RPATH could pick instead). Runs without the card:
#   docker run --rm IMAGE sh /a2/imgcheck.sh       (with this directory mounted at /a2)
# Exits 1 when a family has more than one regular file in the image or a marker is missing.
set -eu
lib=/opt/rocm/core-10.2/lib
bad=0
for so in libhsa-runtime64.so.1 libamdhip64.so.7 libhiprtc.so.7 libhiprtc-builtins.so.7; do
    r=$(readlink -f "$lib/$so")
    files=$(find / -xdev -type f -name "${so%%.so*}.so*" 2>/dev/null | sort)
    n=$(echo "$files" | grep -c . || true)
    echo "$so -> $r ($(stat -c %s "$r") bytes, sha256 $(sha256sum "$r" | cut -c1-16)); regular files of the family in the image: $n"
    [ "$n" -eq 1 ] || { echo "  TWIN: $files"; bad=1; }
    ldconfig -p | grep -F "$so " | sed 's/^/  ldconfig: /'
done
check() { grep -a -q -F "$2" "$(readlink -f "$lib/$1")" && echo "marker in $1: $2" || { echo "MISSING in $1: $2"; bad=1; }; }
check libhsa-runtime64.so.1 '(only types 0, 1 and 2 are supported)'
check libhsa-runtime64.so.1 'GFX7/8 AQL ring buffers must be double-mapped system memory'
check libhsa-runtime64.so.1 'Image support unavailable for GPU agent'
check libamdhip64.so.7 CLR_GFX8_TC_INVALIDATE
check libamdhip64.so.7 CLR_GFX8_TC_RECORD_FENCE
check libhiprtc.so.7 CLR_GFX8_TC_INVALIDATE
bc=$(readlink -f /opt/rocm/amdgcn/bitcode/ockl.bc)
n=$(find / -xdev -type f -name ockl.bc 2>/dev/null | wc -l)
echo "ockl.bc -> $bc ($(stat -c %s "$bc") bytes); ockl.bc files in the image: $n"
[ "$n" -eq 1 ] || bad=1
if /opt/rocm/core-10.2/lib/llvm/bin/llvm-dis -o - "$bc" | grep -q 'call void asm sideeffect "", "v"'; then
    echo "marker in ockl.bc: returning signal atomics"
else
    echo "MISSING in ockl.bc: returning signal atomics"; bad=1
fi
exit $bad
