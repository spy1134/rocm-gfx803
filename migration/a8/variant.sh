#!/bin/bash
# variant.sh NAME [HIP_DEVICE_FLAGS...]: rebuilds only libggml-hip.so of the A8 builder image with other HIP compile
# flags (same sources, same configuration otherwise) and leaves it in $A/libs/NAME/. No card.
set -euo pipefail
N=$1; shift; F="$*"
A=$REPO/workspace/scratch/rocm10/a8
mkdir -p "$A/libs/$N"
docker run --rm --name "a8-vb-$N" -e F="$F" -e U="$(id -u):$(id -g)" -v "$A/libs/$N:/out" \
  --entrypoint bash a8-ollama-builder:b12734-r3 -c '
set -euo pipefail; cd /ollama
# The patched llama.cpp tree stays as the image built it: a second patch pass would fail on patches that touch the
# same lines as later ones.
cmake -S llama/server --preset rocm_v7_2_user_arch -DAMDGPU_TARGETS=gfx803 -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DOLLAMA_LLAMA_CPP_SKIP_COMPAT_PATCH=ON \
  -DCMAKE_HIP_FLAGS="-parallel-jobs=4 $F" > /out/configure.log 2>&1
h=$(sed -n "s/^CMAKE_HIP_FLAGS:STRING=//p" build/llama-server-rocm_v7_2/CMakeCache.txt)
[ "$(echo $h)" = "$(echo -parallel-jobs=4 $F)" ] || { echo "flags not in the cache: $h" >&2; exit 1; }
nice -n 15 ionice -c3 cmake --build build/llama-server-rocm_v7_2 --target ggml-hip --parallel 8 > /out/build.log 2>&1
cp build/llama-server-rocm_v7_2/bin/libggml-hip.so /out/
echo "$F" > /out/flags.txt
(cd build/llama-server-rocm_v7_2/_deps/llama_cpp-src && { git diff HEAD; git ls-files -o --exclude-standard -z | sort -z | xargs -0 cat; } | md5sum) > /out/src-state.txt
chown -R "$U" /out'
echo "variant $N built: $(md5sum "$A/libs/$N/libggml-hip.so")"
