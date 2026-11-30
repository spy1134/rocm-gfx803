#!/bin/sh
# Apply conv-direct-fwd-grouped-oob-10.2.patch (the reason is in its header)
# to a MIOpen source tree from a sparse checkout of rocm-libraries, and make
# sure it landed.
#
# Usage: conv-direct-fwd-grouped-oob-10.2.sh <projects/miopen directory>
set -eu

SRC="${1:?MIOpen source directory (projects/miopen)}"
PATCH="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)/conv-direct-fwd-grouped-oob-10.2.patch"
FILE="$SRC/src/solver/conv_hip_dir2Dfwd_fused.cpp"

[ -f "$FILE" ] || { echo "FATAL: no $FILE" >&2; exit 1; }
# patch -p1, not git apply: see reduce-prod-wrong-identity-10.2.sh.
patch -p1 -d "$SRC" --forward --no-backup-if-mismatch < "$PATCH"
grep -q 'CONV_DIRECT_FWD_GROUPED_OOB_PATCH' "$FILE" \
    || { echo "FATAL: $FILE lacks the marker after patching" >&2; exit 1; }
n=$(grep -c 'if(conv_problem.GetGroupCount() != 1)' "$FILE")
[ "$n" -eq 1 ] || { echo "FATAL: $n group checks in $FILE, expected 1" >&2; exit 1; }
echo "OK: ConvHipDirectFwdFused rejects grouped convolutions"
