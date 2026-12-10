#!/bin/sh
# Compile the code generation reproducers in an image, with that image's hipcc, into OUT/bin. No card needed.
# The merge-sort reproducer of patch 0004 is tools/correctness-suite/pytorch/rocprim_merge_sort_repro.hip.
#
# Usage: build.sh IMAGE OUT
set -eu
IMAGE=${1:?image}; OUT=${2:?out}
HERE="$(cd "$(dirname "$0")" && pwd)"
SUITE="$(cd "$HERE/../../correctness-suite/pytorch" && pwd)"
mkdir -p "$OUT/bin"
OUT="$(cd "$OUT" && pwd)"
echo "image $(docker image inspect --format '{{.Id}}' "$IMAGE") ($IMAGE), build $(date '+%F %T')" > "$OUT/build.log"
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$HERE:/a3:ro" -v "$SUITE:/suite:ro" -v "$OUT:/out" "$IMAGE" sh -c '
    set -e
    for f in /a3/*.hip; do
        n=$(basename "$f" .hip)
        hipcc --offload-arch=gfx803 -O2 "$f" -o "/out/bin/$n" -lhiprtc
        hipcc --offload-arch=gfx803 -O2 --offload-device-only -S "$f" -o "/out/$n.s"
    done
    hipcc --offload-arch=gfx803 -O2 -std=c++17 /suite/rocprim_merge_sort_repro.hip -o /out/bin/mergesort
    hipcc --offload-arch=gfx803 -O2 -std=c++17 --offload-device-only -S /suite/rocprim_merge_sort_repro.hip -o /out/mergesort.s' >> "$OUT/build.log" 2>&1
echo "built: $(ls "$OUT/bin" | tr '\n' ' ')" | tee -a "$OUT/build.log"
