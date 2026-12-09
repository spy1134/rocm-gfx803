#!/bin/sh
# Apply tensile-gfx803-wgm-vgpr-clobber-10.2.patch to Tensile in a rocm-libraries
# checkout and make sure that it applied. The patch file gives the reason and
# the change.
#
# Uses patch -p1: the checkout is sparse, and git apply reports success on a
# sparse checkout without changing anything.
#
# Usage: tensile-gfx803-wgm-vgpr-clobber-10.2.sh <rocm-libraries dir>
set -eu

SRC="${1:?rocm-libraries directory}"
SELF_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
TENSILE="$SRC/shared/tensile"
KWA="$TENSILE/Tensile/KernelWriterAssembly.py"

[ -f "$KWA" ] || { echo "FATAL: $KWA is missing; the sparse checkout lacks shared/tensile" >&2; exit 1; }
patch -p1 -d "$TENSILE" --forward --no-backup-if-mismatch < "$SELF_DIR/tensile-gfx803-wgm-vgpr-clobber-10.2.patch"
grep -q 'not globalParameters\["AsmCaps"\]\[kernel\["ISA"\]\]\["HasSMulHi"\]' "$KWA" \
    || { echo "FATAL: the WGM VGPR clobber patch did not apply to $KWA" >&2; exit 1; }
echo "OK: Tensile WGM VGPR clobber patch applied"
