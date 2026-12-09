#!/bin/bash
# devlib.sh NAME LOG: wait until the dev build that writes LOG has ended ("DEV BUILD EXIT n"), and on exit 0 copy its
# libggml-hip.so and test binary to B6/libs/NAME with the scratch commit. Prints the result.
B6=$REPO/workspace/scratch/rocm10/b6; M1=$REPO/workspace/scratch/rocm10/m1
N=$1 L=$2
until grep -q 'DEV BUILD EXIT' "$L"; do sleep 15; done
grep -q 'DEV BUILD EXIT 0' "$L" || { echo "build failed"; grep -m5 ' error:' "$L"; exit 1; }
mkdir -p "$B6/libs/$N"
cp "$M1/build-hip/bin/libggml-hip.so" "$M1/build-hip/bin/test-backend-ops" "$B6/libs/$N/"
git -C "$M1/src" log --oneline -1 > "$B6/libs/$N/commit.txt"
echo "copied $N: $(cat "$B6/libs/$N/commit.txt") $(md5sum "$B6/libs/$N/libggml-hip.so" | cut -c1-12)"
