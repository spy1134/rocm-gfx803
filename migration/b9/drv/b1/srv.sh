#!/bin/bash
# srv.sh LABEL MODEL [llama-server args]: the B1 image's llama-server as container b1srv on 127.0.0.1:8091, with the
# model (path under $R/ollama) and the given arguments; LLAMA_ARG_FIT_TARGET=$FITT when FITT is set, EXTRA_ENV
# ("-e A=B ...") passed through. Waits until /health answers; the log goes to OUT/srv-LABEL.log when stopped
# (srv.sh --stop LABEL).
R=$REPO; B=$R/workspace/scratch/rocm10/b1; OUT=${OUT:-$B/out}; IMG=${IMG:-b1-ollama:b12734}
if [ "$1" = --stop ]; then
  docker logs b1srv > "$OUT/srv-$2.log" 2>&1; docker rm -f b1srv >/dev/null 2>&1; exit 0
fi
L=$1 M=$2; shift 2
. $LLAMA_B12973_TREE/container-args.sh; gfx803_gpu_args
E=(); [ -n "${FITT:-}" ] && E=(-e LLAMA_ARG_FIT_TARGET=$FITT)
docker rm -f b1srv >/dev/null 2>&1
# shellcheck disable=SC2086
docker run -d --init --name b9-b1srv "${GFX803_ARGS[@]}" "${E[@]}" ${EXTRA_ENV:-} -p 127.0.0.1:8091:8091 \
  -v "$R/ollama:$R/ollama:ro" -e LD_LIBRARY_PATH=/opt/b1/bin -w /opt/b1/bin \
  --entrypoint /opt/b1/bin/llama-server "$IMG" \
  -m "$R/ollama/$M" --no-webui --offline "$@" --host 0.0.0.0 --port 8091 >/dev/null || exit 1
for i in $(seq 900); do
  curl -sf http://127.0.0.1:8091/health >/dev/null && { echo "b1srv up after ${i}s, VRAM $(awk '{printf "%d", $1/1048576}' /sys/class/drm/card1/device/mem_info_vram_used) MiB"; exit 0; }
  docker ps -q -f name=^b1srv$ | grep -q . || { echo "b1srv exited"; docker logs b1srv 2>&1 | tail -20; docker logs b1srv > "$OUT/srv-$L.log" 2>&1; docker rm -f b1srv >/dev/null 2>&1; exit 1; }
  sleep 1
done
echo "b1srv not healthy"; docker logs b1srv > "$OUT/srv-$L.log" 2>&1; docker rm -f b1srv >/dev/null; exit 1
