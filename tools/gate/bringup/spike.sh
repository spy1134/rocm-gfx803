#!/bin/sh
# Runs inside the image. BIN is a directory that outlives the container.
#
#   spike.sh build BIN        compile the test programs into BIN (no GPU needed)
#   spike.sh rocminfo         rocminfo; fails unless gfx803 is a KERNEL_DISPATCH agent
#   spike.sh vadd BIN [N]     N launches (default 1); with N=1 also CLR's queue log, written to
#                             LOG_DIR (default BIN)
#   spike.sh hsavadd BIN [N]  N dispatches (default 1) of the same add through HSA alone
#   spike.sh probe BIN        hsa_queue_probe
#   spike.sh notex BIN        image and texture calls must fail cleanly on gfx803
set -eu

HERE="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"

case "${1:-}" in
build)
    bin=$2
    mkdir -p "$bin"
    hipcc --offload-arch=gfx803 -O2 -o "$bin/vadd" "$HERE/vadd.hip"
    hipcc --offload-arch=gfx803 -O2 -o "$bin/notex" "$HERE/notex.hip"
    for prog in hsa_queue_probe hsa_vadd; do
        /opt/rocm/llvm/bin/clang++ -O2 -std=c++17 -I/opt/rocm/include -o "$bin/$prog" \
            "$HERE/$prog.cpp" -L/opt/rocm/lib -lhsa-runtime64 -Wl,-rpath,/opt/rocm/lib
    done
    /opt/rocm/llvm/bin/clang -x cl -cl-std=CL2.0 -target amdgcn-amd-amdhsa -mcpu=gfx803 \
        -nogpulib -O2 -o "$bin/vadd_kernel.co" "$HERE/vadd_kernel.cl"
    # The kernel must be in the binary as gfx803 code, not only as something the runtime
    # would have to compile. The bundle ids stay readable in the fat binary's header.
    grep -a -q -F 'hip-amdgcn-amd-amdhsa--gfx803' "$bin/vadd" || {
        echo "FAIL vadd has no gfx803 code object" >&2; exit 1; }
    echo "built vadd, notex, hsa_vadd, vadd_kernel.co and hsa_queue_probe in $bin"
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
        # hsa_amd_queue_create accepted. The mask is given in decimal; "0x10" here selects
        # nothing.
        log="${LOG_DIR:-$bin}/clr-queue.log"
        rc=0
        AMD_LOG_LEVEL=3 AMD_LOG_MASK=16 "$bin/vadd" 2> "$log" || rc=$?
        grep 'Created SWq' "$log" || { echo "FAIL no queue creation logged" >&2; exit 1; }
        if grep 'Created SWq' "$log" | grep -v -q ' size 16384 '; then
            echo "FAIL a HIP queue was created smaller than 16384 packets" >&2; exit 1
        fi
        echo "PASS every HIP queue created at 16384 packets"
        exit $rc
    fi
    exec "$bin/vadd" "$n"
    ;;
hsavadd)
    exec "$2/hsa_vadd" "$2/vadd_kernel.co" "${3:-1}"
    ;;
probe)
    exec "$2/hsa_queue_probe"
    ;;
notex)
    exec "$2/notex"
    ;;
*)
    echo "usage: $0 build BIN | rocminfo | vadd BIN [N] | hsavadd BIN [N] | probe BIN | notex BIN" >&2; exit 1 ;;
esac
