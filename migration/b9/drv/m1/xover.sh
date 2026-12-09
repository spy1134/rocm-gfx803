#!/bin/bash
# xover.sh: crossover recheck of the gfx803 prompt attention kernels (129-131) against the tile kernel of the merged
# set (101/128). Dev build of the merged tree plus two measurement-only changes (scratch branch m1dev):
# M1_GCN4_PROMPT_MIN_ROWS overrides the kernels' min_rows (1 = the prompt kernel wherever it applies, 1000000 = the
# tile kernel), and GGML_TBO_GCN4=xover is a perf list of prompt batches of 4-256 query rows at head sizes 64 (f16),
# 128 and 256 (q8_0), GQA 1/2/4/8, 4 K/V heads, 4096 keys. Two rounds, alternating; a speed step: it starts only at
# load <= 4 with no desktop session, and the load is checked again once the card lock is held.
. $LLAMA_B12973_TREE/migration/b9/drv/m1/lib.sh
D=${XLIB:-$R/workspace/scratch/rocm10/m1/libs/m1dev}  # XLIB: another dev build with the same two changes
QC='t=0; while ! awk -v l="$(cut -d" " -f1 /proc/loadavg)" "BEGIN{exit !(l<=4.0)}"; do [ $t -ge 300 ] && { echo "load $(cut -d" " -f1-3 /proc/loadavg) above 4 with the lock held: not run"; exit 99; }; sleep 15; t=$((t+15)); done'
run() {
  . $LLAMA_B12973_TREE/container-args.sh; gfx803_gpu_args
  echo "load before $(cut -d' ' -f1-3 /proc/loadavg)"
  for r in 1 2; do for mr in 1 1000000; do
    echo "== round $r min_rows $mr"
    docker run --rm --name b9-xover "${GFX803_ARGS[@]}" -e GGML_TBO_GCN4=xover -e M1_GCN4_PROMPT_MIN_ROWS=$mr \
      -v "$D/libggml-hip.so:/opt/b1/bin/libggml-hip.so:ro" -v "$D/test-backend-ops:/opt/b1/bin/test-backend-ops-x:ro" \
      -e LD_LIBRARY_PATH=/opt/b1/bin -w /opt/b1/bin --entrypoint /opt/b1/bin/test-backend-ops-x "$IMG" \
      perf -b ROCm0 -o FLASH_ATTN_EXT 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -E 'FLASH_ATTN_EXT|error' || return 1
  done; done
  echo "load after $(cut -d' ' -f1-3 /proc/loadavg)"
}
export -f run; export D QC
for i in $(seq 40); do
  [ -e "$OUT/xover.done" ] && break
  until awk '{exit !($1 <= 4)}' /proc/loadavg && ! desktop_up; do sleep 60; done
  step xover 3600 bash -c 'eval "$QC" || exit 99; run'
done
echo "XOVER DONE"
