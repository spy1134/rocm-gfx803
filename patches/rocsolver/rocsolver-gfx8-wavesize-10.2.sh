#!/bin/sh
# Apply rocsolver-gfx8-wavesize-10.2.patch (the reason is in its header) to a
# rocSOLVER source tree from a sparse checkout of rocm-libraries, and make sure
# it landed.
#
# Usage: rocsolver-gfx8-wavesize-10.2.sh <projects/rocsolver directory>
set -eu

SRC="${1:?rocSOLVER source directory (projects/rocsolver)}"
PATCH="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)/rocsolver-gfx8-wavesize-10.2.patch"
FILE="$SRC/library/src/include/lib_device_helpers.hpp"

[ -f "$FILE" ] || { echo "FATAL: no $FILE" >&2; exit 1; }
# patch -p1, not git apply: the tree is a subdirectory of the monorepo
# checkout, where git apply skips the patch and still exits 0.
patch -p1 -d "$SRC" --forward --no-backup-if-mismatch < "$PATCH"
grep -q '^#if defined(__GFX8__) || defined(__GFX9__)$' "$FILE" \
    || { echo "FATAL: $FILE lacks the GFX8 wave size after patching" >&2; exit 1; }
n=$(grep -c 'constexpr int WarpSize = 64;' "$FILE")
[ "$n" -eq 1 ] || { echo "FATAL: $n definitions of WarpSize 64 in $FILE" >&2; exit 1; }
echo "OK: rocSOLVER uses 64-lane WarpSize on GFX8"
