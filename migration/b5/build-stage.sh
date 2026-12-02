#!/bin/bash
# build-stage.sh NAME COMMIT [targets]: check out COMMIT of the scratch llama.cpp tree (workspace/scratch/rocm10/b5/src,
# the source the b5-dev container builds), build the HIP backend there (ninja, 8 jobs, nice 15) and keep the
# library as workspace/scratch/rocm10/b5/libs/NAME/libggml-hip.so.
set -e
B=$REPO/workspace/scratch/rocm10/b5
N=$1 C=$2; shift 2
T=${*:-ggml-hip}
git -C $B/src checkout -q --detach "$C"
git -C $B/src status --short | grep -v '^??' && { echo "src tree not clean"; exit 1; }
echo "building $N at $(git -C $B/src log --oneline -1)"
docker exec b5-dev bash -c "cd /build && nice -n 15 ninja -j8 $T"
mkdir -p $B/libs/$N
cp $B/build-hip/bin/libggml-hip.so $B/libs/$N/
git -C $B/src log --oneline -1 > $B/libs/$N/commit.txt
echo "BUILT $N"
