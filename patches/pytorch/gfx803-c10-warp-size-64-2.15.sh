#!/bin/sh
# Apply gfx803-c10-warp-size-64-2.15.patch (the reason is in its header) to a
# PyTorch checkout and make sure it landed.
#
# Usage: gfx803-c10-warp-size-64-2.15.sh <PyTorch checkout>
set -eu
SRC="${1:?PyTorch checkout}"
PATCH="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)/gfx803-c10-warp-size-64-2.15.patch"
FILE="$SRC/torch/headeronly/macros/Macros.h"
git -C "$SRC" rev-parse --is-inside-work-tree > /dev/null 2>&1 || { echo "FATAL: $SRC is not a git checkout" >&2; exit 1; }
git -C "$SRC" apply "$PATCH"
n=$(grep -c '^#if defined(__GFX8__) || defined(__GFX9__)$' "$FILE" || true)
[ "$n" -eq 1 ] || { echo "FATAL: $FILE: device C10_WARP_SIZE is not 64 on GFX8" >&2; exit 1; }
n=$(grep -c '^#elif defined(__GFX8__) || defined(__GFX9__)$' "$FILE" || true)
[ "$n" -eq 1 ] || { echo "FATAL: $FILE: C10_WARP_SIZE bounds are not 64 on GFX8" >&2; exit 1; }
n=$(grep -c 'defined(__GFX9__)' "$FILE")
[ "$n" -eq 2 ] || { echo "FATAL: $FILE: $n tests of __GFX9__, expected the two patched ones" >&2; exit 1; }
echo "OK: C10_WARP_SIZE is 64 in GFX8 device code"
