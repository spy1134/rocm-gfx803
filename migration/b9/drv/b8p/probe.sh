#!/bin/bash
# probe.sh IMG BIN [docker -e args...]: one bwprobe run in IMG (BIN = bwprobe built with that image's hipcc into
# workspace/scratch/rocm10/b8p10, e.g. hipcc -O2 --offload-arch=gfx803 migration/b8p/bwprobe.hip -o bw102), output on
# stdout. QTYPES=1 also samples the KFD queue types of every process while it runs (type 0 compute, 1 SDMA).
img=$1 bin=$2; shift 2
D=$REPO/workspace/scratch/rocm10/b8p10
. $LLAMA_B12973_TREE/container-args.sh; gfx803_gpu_args
if [ "${QTYPES:-0}" = 1 ]; then
  ( for i in $(seq 60); do for q in /sys/class/kfd/kfd/proc/*/queues/*; do
      [ -e "$q/type" ] && echo "pid $(basename "$(dirname "$(dirname "$q")")") queue $(basename "$q") type $(cat "$q/type")"
    done; sleep 0.1; done | sort -u > "$D/qtypes.$$" ) &
  w=$!
fi
docker run --rm --name b9-probe "${GFX803_ARGS[@]}" "$@" -v "$D:/w" -w /w --entrypoint "/w/$bin" "$img" 400
rc=$?
[ -n "${w:-}" ] && { wait "$w"; cat "$D/qtypes.$$"; rm -f "$D/qtypes.$$"; }
exit $rc
