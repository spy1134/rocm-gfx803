#!/bin/bash
# build-stage.sh NAME COMMIT: check out COMMIT of the scratch llama.cpp tree (workspace/scratch/rocm10/b4/src, which
# the b4-dev container builds), build the HIP backend and test-backend-ops there (ninja, 8 jobs, nice 15) and keep
# the library as workspace/scratch/rocm10/b4/libs/NAME/libggml-hip.so.
set -e
B=$REPO/workspace/scratch/rocm10/b4
N=$1 C=$2
[ "$(df --output=avail -BG $DATA | tail -1 | tr -dc 0-9)" -ge 40 ] || { echo "under 40 GB free"; exit 1; }
git -C $B/src checkout -q --detach "$C"
git -C $B/src status --short | grep -v '^??' && { echo "src tree not clean"; exit 1; }
echo "building $N at $(git -C $B/src log --oneline -1)"
docker exec b4-dev bash -c "cd /build && nice -n 15 ninja -j8 ggml-hip test-backend-ops" 2>&1 | grep -v '^\[' | grep -v '^$' || true
docker exec b4-dev bash -c "cd /build && ninja -n ggml-hip | grep -q 'no work to do'" || { echo "build failed"; exit 1; }
mkdir -p $B/libs/$N
cp $B/build-hip/bin/libggml-hip.so $B/libs/$N/
git -C $B/src log --oneline -1 > $B/libs/$N/commit.txt
echo "BUILT $N"
