#!/bin/bash
# sync-build.sh [cpu] [hip]: copy the files that differ from the B2 branch (b3/src, git diff b2 base) into b3-dev's two
# build trees, rebuild the named trees (8 jobs, nice 15) and copy the products to b3/bin (CPU tree bin/ + libggml-hip.so).
set -euo pipefail
B=$REPO/workspace/scratch/rocm10/b3
cd $B/src
FILES=$(git diff --name-only 9636ca738; git ls-files --others --exclude-standard)
for t in llama-server-cpu llama-server-rocm_v7_2; do
  for f in $FILES; do docker cp "$f" "b3-dev:/ollama/build/$t/_deps/llama_cpp-src/$f"; done
done
for w in "$@"; do
  case $w in
    cpu) docker exec b3-dev bash -c 'cd /ollama && nice -n 15 cmake --build build/llama-server-cpu --parallel 8 2>&1 | tail -3' ;;
    hip) docker exec b3-dev bash -c 'cd /ollama && nice -n 15 cmake --build build/llama-server-rocm_v7_2 --parallel 8 2>&1 | tail -3' ;;
  esac
done
rm -rf $B/bin.new; mkdir $B/bin.new
docker cp b3-dev:/ollama/build/llama-server-cpu/bin/. $B/bin.new/
docker exec b3-dev bash -c 'ls /ollama/build/llama-server-rocm_v7_2/bin/libggml-hip.so' >/dev/null
docker cp b3-dev:/ollama/build/llama-server-rocm_v7_2/bin/libggml-hip.so $B/bin.new/
rm -rf $B/bin.old; [ -d $B/bin ] && mv $B/bin $B/bin.old; mv $B/bin.new $B/bin
echo "bin updated: $(ls $B/bin | wc -l) files"
