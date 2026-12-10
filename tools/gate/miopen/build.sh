#!/bin/sh
# Build the MIOpen checks of this directory and the correctness suite against the MIOpen of the
# image this runs in. No GPU needed.
#
#   build.sh OUT     binaries go to OUT/bin (this directory's) and OUT/suite-bin (the suite's)
set -eu
OUT="${1:?output directory}"
HERE="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
ROCM=/opt/rocm/core-10.2
mkdir -p "$OUT/bin"
for src in fusion_grouped bn_fwd_train comgr_route; do
    hipcc -O2 --offload-arch=gfx803 "$HERE/$src.cpp" -o "$OUT/bin/$src" \
        -I"$ROCM/include" -L"$ROCM/lib" -lMIOpen
done
sh "$HERE/../../correctness-suite/build.sh" "$OUT/suite-bin" "$ROCM"
echo "built: $(ls "$OUT/bin" | tr '\n' ' ')"
