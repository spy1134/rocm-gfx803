#!/bin/sh
# Apply miopendriver-bn-reference-epsilon-10.2.patch (the reason is in its
# header) to a MIOpen source tree from a sparse checkout of rocm-libraries,
# and make sure it landed.
#
# Usage: miopendriver-bn-reference-epsilon-10.2.sh <projects/miopen directory>
set -eu

SRC="${1:?MIOpen source directory (projects/miopen)}"
PATCH="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)/miopendriver-bn-reference-epsilon-10.2.patch"
HOST="$SRC/test/fusionHost.hpp"
DRIVER="$SRC/driver/bn_driver.hpp"

for f in "$HOST" "$DRIVER"; do [ -f "$f" ] || { echo "FATAL: no $f" >&2; exit 1; }; done
# patch -p1, not git apply: see reduce-prod-wrong-identity-10.2.sh.
patch -p1 -d "$SRC" --forward --no-backup-if-mismatch < "$PATCH"
n=$(grep -c 'sqrt(variance_accum)' "$HOST" || true)
[ "$n" -eq 0 ] || { echo "FATAL: $HOST still has $n variances without epsilon" >&2; exit 1; }
n=$(grep -c '^ *EPSILON);$' "$DRIVER")
[ "$n" -eq 4 ] || { echo "FATAL: $n of 4 host-reference calls in $DRIVER pass EPSILON" >&2; exit 1; }
echo "OK: MIOpenDriver's batch-norm backward reference uses epsilon"
