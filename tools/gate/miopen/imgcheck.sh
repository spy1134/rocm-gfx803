#!/bin/sh
# Image check of the gfx803 MIOpen, without a GPU: one libMIOpen file, the one the SONAME link
# resolves to, carrying the patched kernel sources; MIOpenDriver loads it; every needed library
# resolves; no MIOpen database for gfx803 in the image; the user database name it will use.
# Exit code 0 only if every check passes.
#
#   docker run --rm -v <repo>/tools/gate/miopen:/t:ro IMAGE sh /t/imgcheck.sh
set -u
LIB=/opt/rocm/core-10.2/lib
bad=0
fail() { echo "FAIL: $*"; bad=1; }
resolved=$(readlink -f "$LIB/libMIOpen.so.1")
echo "libMIOpen.so.1 -> $resolved ($(stat -c%s "$resolved") bytes, sha256 $(sha256sum "$resolved" | cut -c1-16))"
files=$(find / -xdev -type f -name 'libMIOpen.so*' 2>/dev/null)
[ "$files" = "$resolved" ] || fail "libMIOpen files: $files"
for m in miopenWinogradF2x3XformIn REDUCE_PROD_WRONG_IDENTITY_PATCH BN_SPATIAL_VARIANT1_UNALIGNED_HW; do
    grep -a -q -F "$m" "$resolved" && echo "carries $m" || fail "$resolved lacks $m"
done
readelf -d "$resolved" | grep -q libhipblaslt && fail "$resolved links hipBLASLt"
missing=$(ldd "$resolved" | grep 'not found')
[ -z "$missing" ] || fail "$resolved: $missing"
driver=$(readlink -f /opt/rocm/bin/MIOpenDriver)
loaded=$(ldd "$driver" | awk '$1 == "libMIOpen.so.1" {print $3}')
[ "$(readlink -f "$loaded")" = "$resolved" ] && echo "MIOpenDriver ($driver) loads $resolved" || fail "MIOpenDriver loads '$loaded'"
# dpkg's alternatives database keeps a text file of the same name.
n=$(find / -xdev -type f -name 'MIOpenDriver' ! -path '/var/lib/dpkg/alternatives/*' 2>/dev/null | wc -l)
[ "$n" -eq 1 ] || fail "$n MIOpenDriver files"
db=$(find / -xdev \( -name 'gfx803*' -o -name 'gfx80_*' \) -path '*miopen*' 2>/dev/null)
[ -z "$db" ] && echo "no gfx803 MIOpen database in the image" || echo "gfx803 MIOpen database files: $db"
echo "user database suffix: $(strings "$resolved" | grep -m1 -E '^HIP\.[0-9]+_[0-9]+_[0-9]+_')"
echo "default user db / kernel cache: $(strings "$resolved" | grep -m2 -E '^~/\.(config|cache)/miopen/$' | tr '\n' ' ')"
[ "$bad" -eq 0 ] && echo "PASS" || echo "FAIL"
exit "$bad"
