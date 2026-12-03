#!/bin/bash
# prepare-bins.sh [IMG]: $A8/bin-<v> for every variant in $A8/libs: the image's /opt/b1/bin (tools, CPU libraries)
# with that variant's libggml-hip.so. No card.
set -euo pipefail
IMG=${1:-a8-ollama:b12734-r3}
A8=$REPO/workspace/scratch/rocm10/a8
c=$(docker create "$IMG"); rm -rf "$A8/bin-image"; docker cp "$c:/opt/b1/bin" "$A8/bin-image"; docker rm "$c" >/dev/null
for d in "$A8"/libs/*/; do
  v=$(basename "$d"); rm -rf "$A8/bin-$v"; cp -a "$A8/bin-image" "$A8/bin-$v"
  cp "$d/libggml-hip.so" "$A8/bin-$v/libggml-hip.so"
  echo "bin-$v: $(md5sum < "$A8/bin-$v/libggml-hip.so" | cut -c1-12) flags [$(cat "$d/flags.txt")]"
done
echo "bin-image: $(md5sum < "$A8/bin-image/libggml-hip.so" | cut -c1-12)"
