#!/bin/bash
# isa.sh IMG|LIBFILE DIR: register metadata of every gfx803 kernel in the image's (or the given) libggml-hip.so:
# B5's meta.sh run in the builder image (DIR/kernels.tsv: name, VGPRs, VGPR spills, SGPR spills, scratch bytes, LDS).
set -e
S=$1 D=$2; mkdir -p "$D"
if [ -f "$S" ]; then cp "$S" "$D/libggml-hip.so"
else c=$(docker create "$S"); docker cp "$c:/opt/b1/bin/libggml-hip.so" "$D/libggml-hip.so"; docker rm "$c" >/dev/null; fi
docker run --rm --user "$(id -u):$(id -g)" -v "$D:/d" \
  -v $REPO/workspace/scratch/rocm10/b5/isa/meta.sh:/meta.sh:ro \
  --entrypoint bash b2-ollama-builder:b12734 /meta.sh /d
