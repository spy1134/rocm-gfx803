#!/bin/bash
# ov/ab.sh LABEL IMG MODEL(q|g) ROUNDS LIBDIR|- [docker -e args...]: one llama-server (container ov-srv, port 8099) from
# IMG's binaries with the B8p speed arguments (list cache, all misses on the CPU, fit margin + 256 MiB), the dev host
# libraries of LIBDIR (libggml-base, libllama) mounted over the image's unless LIBDIR is '-', rep.py ROUNDS
# rounds of chat-length prompts (0 = none), BENCH=1 adds the gate's bench set, server log kept. Called through gpu-step.sh, one run per call.
# CNAME = container name (default ov-srv), SRVARGS = extra llama-server arguments (after the tag's, so they win),
# PEAKLOG = file that gets the peak VRAM (MiB, sampled every 0.1 s from container start to stop).
l=$1 img=$2 mdl=$3 rounds=$4 lib=$5; shift 5
S=${OVOUT:-$REPO/workspace/scratch/rocm10/ov}
R=$REPO
. $LLAMA_B12973_TREE/migration/b9/drv/b1/bench-lib.sh
. $LLAMA_B12973_TREE/container-args.sh; gfx803_gpu_args
vram() { awk '{printf "%d", $1/1048576}' /sys/class/drm/card1/device/mem_info_vram_used; }
L="--moe-cache-cpu-share 1 --moe-cache-list /moe-hot"
case $mdl in q) M=$Q35; A=($Q35_ARGS $L);; g) M=$GEMMA; A=($GEMMA_ARGS $L);; esac
# shellcheck disable=SC2206
A+=(${SRVARGS:-})
C=${CNAME:-b9-ov-srv}
X=()
if [ "$lib" != - ]; then
  for f in libggml-base.so.1.0.0 libllama.so.1.0.0; do X+=(-v "$lib/$f:/opt/b1/bin/$f:ro"); done
fi
ft=$(( $(ollama_fitt) + 256 ))
echo "$l: image $img $(docker image inspect -f '{{.Id}}' "$img" | cut -c8-19), libs $lib, model $mdl, fit $ft, env $*, load $(cut -d' ' -f1-3 /proc/loadavg)"
docker rm -f "$C" >/dev/null 2>&1
pk=""
if [ -n "${PEAKLOG:-}" ]; then
  ( m=0; while :; do v=$(vram); [ "$v" -gt "$m" ] && { m=$v; echo "$m" > "$PEAKLOG"; }; sleep 0.1; done ) & pk=$!
  trap 'kill $pk 2>/dev/null' EXIT
fi
t0=$(date +%s.%N)
docker run -d --init --name "$C" "${GFX803_ARGS[@]}" -e LD_LIBRARY_PATH=/opt/b1/bin "${X[@]}" "$@" \
  -e LLAMA_ARG_FIT_TARGET=$ft -p 127.0.0.1:8099:8099 -v "$R/ollama:$R/ollama:ro" -v "$R/ollama/moe-hot:/moe-hot:ro" \
  -w /opt/b1/bin --entrypoint /opt/b1/bin/llama-server "$img" \
  -m "$R/ollama/$M" "${A[@]}" -lv 4 --no-webui --offline --host 0.0.0.0 --port 8099 >/dev/null || exit 1
up=0
for i in $(seq 1800); do
  curl -sf http://127.0.0.1:8099/health >/dev/null && { up=1; break; }
  docker ps -q -f "name=^$C$" | grep -q . || break
  sleep 0.5
done
t1=$(date +%s.%N)
if [ $up = 0 ]; then echo "server did not come up"; docker logs "$C" > "$S/out/srv-$l.log" 2>&1; docker rm -f "$C" >/dev/null 2>&1; [ -n "$pk" ] && kill $pk; exit 1; fi
echo "server up after $(echo "$t1 - $t0" | bc) s, VRAM $(vram) MiB"
rc=0
if [ "$rounds" -gt 0 ]; then python3 $LLAMA_B12973_TREE/migration/b9/drv/ov/rep.py http://127.0.0.1:8099 "$S/out/$l.json" "$rounds"; rc=$?; fi
# BENCH=1: also the B6/B7 gate's bench set (greedy texts of 256 tokens with generation speed, 2k and 8k prompts)
if [ "${BENCH:-0}" = 1 ] && [ $rc = 0 ]; then
  mkdir -p "$S/out/bench"
  SERVER_URL=http://127.0.0.1:8099 python3 $LLAMA_B12973_TREE/migration/b9/drv/b3/llmbench.py server x "$l" "$S/out/bench" 256; rc=$?
fi
docker stop -t 60 "$C" >/dev/null 2>&1; docker logs "$C" > "$S/out/srv-$l.log" 2>&1; docker rm -f "$C" >/dev/null 2>&1
[ -n "$pk" ] && { kill $pk; echo "peak VRAM $(cat "$PEAKLOG") MiB"; }
echo "load at end $(cut -d' ' -f1-3 /proc/loadavg)"
exit $rc
