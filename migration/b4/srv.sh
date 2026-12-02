#!/bin/bash
# srv.sh LABEL MODEL [llama-server args]: the image (IMG)'s llama-server as container b4srv on 127.0.0.1:8094, with the
# model (path under $R/ollama) and the given arguments; LLAMA_ARG_FIT_TARGET=$FITT when FITT is set, EXTRA_ENV
# ("-e A=B ...") passed through. Waits until /health answers; the log goes to OUT/srv-LABEL.log when stopped
# (srv.sh --stop LABEL).
R=$REPO; B=$R/workspace/scratch/rocm10/b4; OUT=${OUT:-$B/out}; IMG=${IMG:-b2-ollama:b12734}
if [ "$1" = --stop ]; then
  docker logs b4srv > "$OUT/srv-$2.log" 2>&1; docker rm -f b4srv >/dev/null 2>&1; exit 0
fi
L=$1 M=$2; shift 2
. $LLAMA_TREE/container-args.sh; gfx803_gpu_args
E=(); [ -n "${FITT:-}" ] && E=(-e LLAMA_ARG_FIT_TARGET=$FITT)
docker rm -f b4srv >/dev/null 2>&1
# shellcheck disable=SC2086
docker run -d --init --name b4srv "${GFX803_ARGS[@]}" "${E[@]}" ${EXTRA_ENV:-} -p 127.0.0.1:8094:8094 \
  -v "$R/ollama:$R/ollama:ro" -e LD_LIBRARY_PATH=/opt/b1/bin -w /opt/b1/bin \
  --entrypoint /opt/b1/bin/llama-server "$IMG" \
  -m "$R/ollama/$M" --no-webui --offline "$@" --host 0.0.0.0 --port 8094 >/dev/null || exit 1
for i in $(seq 900); do
  curl -sf http://127.0.0.1:8094/health >/dev/null && { echo "b4srv up after ${i}s, VRAM $(awk '{printf "%d", $1/1048576}' /sys/class/drm/card1/device/mem_info_vram_used) MiB"; exit 0; }
  docker ps -q -f name=^b4srv$ | grep -q . || { echo "b4srv exited"; docker logs b4srv 2>&1 | tail -20; docker logs b4srv > "$OUT/srv-$L.log" 2>&1; docker rm -f b4srv >/dev/null 2>&1; exit 1; }
  sleep 1
done
echo "b4srv not healthy"; docker logs b4srv > "$OUT/srv-$L.log" 2>&1; docker rm -f b4srv >/dev/null; exit 1
