#!/bin/sh
# Apply bn-spatial-variant1-unaligned-hw-10.2.patch (the reason is in its
# header) to a MIOpen source tree from a sparse checkout of rocm-libraries,
# and make sure it landed.
#
# Usage: bn-spatial-variant1-unaligned-hw-10.2.sh <projects/miopen directory>
set -eu

SRC="${1:?MIOpen source directory (projects/miopen)}"
PATCH="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)/bn-spatial-variant1-unaligned-hw-10.2.patch"
FWD="$SRC/src/kernels/MIOpenBatchNormFwdTrainSpatial.cpp"
BWD="$SRC/src/kernels/MIOpenBatchNormBwdSpatial.cpp"

for f in "$FWD" "$BWD"; do [ -f "$f" ] || { echo "FATAL: no $f" >&2; exit 1; }; done
# patch -p1, not git apply: see reduce-prod-wrong-identity-10.2.sh.
patch -p1 -d "$SRC" --forward --no-backup-if-mismatch < "$PATCH"
for f in "$FWD" "$BWD"; do
    n=$(grep -c 'BN_SPATIAL_VARIANT1_UNALIGNED_HW' "$f")
    [ "$n" -eq 1 ] || { echo "FATAL: $n markers in $f, expected 1" >&2; exit 1; }
done
grep -q 'mio_bn_config::hw % 4 == 0)' "$FWD" \
    || { echo "FATAL: $FWD lacks the H*W % 4 condition" >&2; exit 1; }
n=$(grep -c 'lid << 2' "$BWD" || true)
[ "$n" -eq 0 ] || { echo "FATAL: $BWD still steps by lid << 2 ($n places)" >&2; exit 1; }
echo "OK: batch-norm variant 1 reads stay inside a channel plane"
