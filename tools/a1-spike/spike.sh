#!/bin/sh
# Runs inside the image. BIN is a directory that outlives the container.
#
#   spike.sh build BIN        compile vadd and hsa_queue_probe into BIN (no GPU needed)
#   spike.sh rocminfo         rocminfo; fails unless gfx803 is a KERNEL_DISPATCH agent
#   spike.sh vadd BIN [N]     N launches (default 1); with N=1 also CLR's queue log, written to
#                             LOG_DIR (default BIN)
#   spike.sh probe BIN        hsa_queue_probe
set -eu

HERE="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"

case "${1:-}" in
build)
    bin=$2
    mkdir -p "$bin"
    hipcc --offload-arch=gfx803 -O2 -o "$bin/vadd" "$HERE/vadd.hip"
    /opt/rocm/llvm/bin/clang++ -O2 -std=c++17 -I/opt/rocm/include -o "$bin/hsa_queue_probe" \
        "$HERE/hsa_queue_probe.cpp" -L/opt/rocm/lib -lhsa-runtime64 -Wl,-rpath,/opt/rocm/lib
    # The kernel must be in the binary as gfx803 code, not only as something the runtime
    # would have to compile. The bundle ids stay readable in the fat binary's header.
    grep -a -q -F 'hip-amdgcn-amd-amdhsa--gfx803' "$bin/vadd" || {
        echo "FAIL vadd has no gfx803 code object" >&2; exit 1; }
    echo "built $bin/vadd and $bin/hsa_queue_probe"
    ;;
rocminfo)
    out=$(rocminfo)
    echo "$out"
    echo "$out" | awk '/^  Name:/ {name=$2} /KERNEL_DISPATCH/ && name=="gfx803" {found=1} END {exit !found}' || {
        echo "FAIL gfx803 is not listed as a KERNEL_DISPATCH agent" >&2; exit 1; }
    echo "PASS gfx803 listed as a KERNEL_DISPATCH agent"
    ;;
vadd)
    bin=$2
    n=${3:-1}
    if [ "$n" = 1 ]; then
        # Level 3 with the queue mask: CLR logs each queue it creates with the size that
        # hsa_amd_queue_create accepted.
        log="${LOG_DIR:-$bin}/clr-queue.log"
        rc=0
        AMD_LOG_LEVEL=3 AMD_LOG_MASK=0x10 "$bin/vadd" 2> "$log" || rc=$?
        grep 'Created SWq' "$log" || { echo "FAIL no queue creation logged" >&2; exit 1; }
        if grep 'Created SWq' "$log" | grep -v -q ' size 16384 '; then
            echo "FAIL a HIP queue was created smaller than 16384 packets" >&2; exit 1
        fi
        echo "PASS every HIP queue created at 16384 packets"
        exit $rc
    fi
    exec "$bin/vadd" "$n"
    ;;
probe)
    exec "$2/hsa_queue_probe"
    ;;
*)
    echo "usage: $0 build BIN | rocminfo | vadd BIN [N] | probe BIN" >&2; exit 1 ;;
esac
