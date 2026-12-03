#!/bin/bash
# isa.sh IMG|LIBFILE DIR: kmeta.sh over the image's /opt/b1/bin/libggml-hip.so (or the given file), in the 10.2
# toolchain image, without the card. Output DIR/kernels.tsv.
set -e
S=$1 D=$2; mkdir -p "$D"
if [ -f "$S" ]; then cp "$S" "$D/libggml-hip.so"
else c=$(docker create "$S"); docker cp "$c:/opt/b1/bin/libggml-hip.so" "$D/libggml-hip.so"; docker rm "$c" >/dev/null; fi
docker run --rm --user "$(id -u):$(id -g)" -v "$(realpath "$D"):/d" \
  -v $LLAMA_TREE/migration/a8/kmeta.sh:/kmeta.sh:ro \
  --entrypoint nice rocm-gfx803:rocm10.2-r3-toolchain -n 15 bash /kmeta.sh /d
