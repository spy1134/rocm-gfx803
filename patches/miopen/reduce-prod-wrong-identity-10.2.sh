#!/bin/sh
# Apply reduce-prod-wrong-identity-10.2.patch (the reason is in its header) to
# a MIOpen source tree from a sparse checkout of rocm-libraries, and make sure
# it landed.
#
# Usage: reduce-prod-wrong-identity-10.2.sh <projects/miopen directory>
set -eu

SRC="${1:?MIOpen source directory (projects/miopen)}"
PATCH="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)/reduce-prod-wrong-identity-10.2.patch"
FILE="$SRC/src/kernels/MIOpenReduceCalculation.cpp"

[ -f "$FILE" ] || { echo "FATAL: no $FILE" >&2; exit 1; }
# patch -p1, not git apply: the tree is a subdirectory of the monorepo
# checkout, where git apply skips the patch and still exits 0.
patch -p1 -d "$SRC" --forward --no-backup-if-mismatch < "$PATCH"
n=$(grep -c 'REDUCE_PROD_WRONG_IDENTITY_PATCH' "$FILE")
[ "$n" -eq 2 ] || { echo "FATAL: $n markers in $FILE, expected 2" >&2; exit 1; }
n=$(grep -c 'op == ReduceCalculationOp_t::Prod ? 1 : 0' "$FILE")
[ "$n" -eq 2 ] || { echo "FATAL: $n identity seeds in $FILE, expected 2" >&2; exit 1; }
echo "OK: ReduceCalculation seeds Prod with 1"
