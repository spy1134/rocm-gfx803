#!/bin/bash
# p100/run.sh: patch 100's Q5_K/Q6_K tile widths like for like. One test binary (the p1-p100-builder:scratch build's
# test-backend-ops, GGML_TBO_GCN4=p100w list) runs two libggml-hip.so that differ only in 100's table: "cur" =
# ov-ollama:b12734-r5's (every Q5_K/Q6_K width), "narrow" = the builder's (Q5_K/Q6_K tiles no wider than 32). Both
# mounted into ov-ollama:b12734-r5. Steps: correctness (p100w list and the stock MUL_MAT q5_K/q6_K cases, each
# library), then perf in two rounds alternating cur, narrow, narrow, cur (waits for load <= 4).
# Output in $P1/p100/ (*.log, summary.txt, ends "P100 DONE"); reruns skip finished steps.
P1=${P1:-$REPO/workspace/scratch/rocm10/p1}; O=$P1/p100
G=$REPO/workspace/gpu-step.sh
IMG=ov-ollama:b12734-r5 BLD=p1-p100-builder:scratch
mkdir -p "$O/libs/cur" "$O/libs/narrow" && cd "$O" || exit 1
if [ ! -s libs/narrow/libggml-hip.so ]; then
  c=$(docker create --name p1-p100-x "$BLD") || exit 1
  docker cp "$c:/opt/b1/bin/test-backend-ops" libs/narrow/ && docker cp "$c:/opt/b1/bin/libggml-hip.so" libs/narrow/
  docker rm p1-p100-x >/dev/null
  c=$(docker create --name p1-p100-y "$IMG") || exit 1
  docker cp "$c:/opt/b1/bin/libggml-hip.so" libs/cur/; docker rm p1-p100-y >/dev/null
  md5sum libs/*/* | tee -a summary.txt
fi
. $LLAMA_TREE/container-args.sh; gfx803_gpu_args
tbo() {  # LABEL LIB ARGS...: one test-backend-ops run in its own container
  local l=$1 lib=$2; shift 2
  [ -e "$l.done" ] && return 0
  [ "${QUIET:-0}" = 1 ] && until awk '{exit !($1 <= 4)}' /proc/loadavg; do sleep 30; done
  echo "$(date +%T) $l start, load $(cut -d' ' -f1-3 /proc/loadavg)" >> summary.txt
  GPU_HEAVY=1 "$G" 3600 docker run --rm --name "p1-p100-$l" "${GFX803_ARGS[@]}" -e LD_LIBRARY_PATH=/opt/b1/bin \
    -e GGML_TBO_GCN4="${LIST:-p100w}" -v "$O/libs/narrow/test-backend-ops:/opt/b1/bin/test-backend-ops:ro" \
    -v "$O/libs/$lib/libggml-hip.so:/opt/b1/bin/libggml-hip.so:ro" -w /opt/b1/bin \
    --entrypoint /opt/b1/bin/test-backend-ops "$IMG" "$@" > "$l.log" 2>&1
  local rc=$?
  docker rm -f "p1-p100-$l" >/dev/null 2>&1
  echo "$(date +%T) $l rc=$rc $(sed 's/\x1b\[[0-9;]*m//g' "$l.log" | grep -E 'tests passed' | tail -1)" | tee -a summary.txt
  [ $rc = 0 ] && touch "$l.done"
  if [ $rc = 75 ] || [ $rc = 76 ]; then echo "STOP rc=$rc" | tee -a summary.txt; exit $rc; fi
}
for lib in cur narrow; do
  tbo eval-$lib $lib -b ROCm0 -o MUL_MAT,MUL_MAT_ID
done
for lib in cur narrow; do
  # the stock case list: a GGML_TBO_GCN4 value the binary does not know leaves it unchanged
  LIST=stock tbo stock-$lib $lib -b ROCm0 -o MUL_MAT -p 'type_a=q[56]_K'
done
QUIET=1
for r in 1 2; do
  case $r in 1) o="cur narrow";; 2) o="narrow cur";; esac
  for lib in $o; do tbo perf-$lib-$r $lib perf -b ROCm0 -o MUL_MAT,MUL_MAT_ID; done
done
echo "P100 DONE $(date +%T)" | tee -a summary.txt
