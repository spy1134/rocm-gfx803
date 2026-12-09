#!/bin/bash
# srv.sh LABEL MODEL [llama-server args]: llama-server from BIN (default: the B3 build products, mounted over the
# image's /opt/b1/bin) as container b9-srv on 127.0.0.1:8091, model path under $R/ollama, the given arguments;
# LLAMA_ARG_FIT_TARGET=$FITT when FITT is set, EXTRA_ENV ("-e A=B ...") passed through, the hot lists mounted at
# /moe-hot. Waits for /health; srv.sh --stop LABEL writes the log to OUT/srv-LABEL.log after a clean stop.
R=$REPO; B=$R/workspace/scratch/rocm10/b3; OUT=${OUT:-$B/out}; IMG=${IMG:?set IMG}
BIN=${BIN:-$B/bin}
if [ "$1" = --stop ]; then
  docker stop -t 120 b9-srv >/dev/null 2>&1; docker logs b9-srv > "$OUT/srv-$2.log" 2>&1; docker rm -f b9-srv >/dev/null 2>&1; exit 0
fi
L=$1 M=$2; shift 2
. $LLAMA_B12973_TREE/container-args.sh; gfx803_gpu_args
E=(); [ -n "${FITT:-}" ] && E=(-e LLAMA_ARG_FIT_TARGET=$FITT)
V=(); [ "$BIN" != none ] && V=(-v "$BIN:/opt/b1/bin:ro")
docker rm -f b9-srv >/dev/null 2>&1
echo "b9-srv: image $IMG $(docker image inspect -f '{{.Id}}' "$IMG" | cut -c8-19), bin $BIN"
# shellcheck disable=SC2086
docker run -d --init --name b9-srv "${GFX803_ARGS[@]}" "${E[@]}" ${EXTRA_ENV:-} -p 127.0.0.1:8091:8091 \
  -v "$R/ollama:$R/ollama:ro" -v "$R/ollama/moe-hot:/moe-hot:ro" "${V[@]}" -e LD_LIBRARY_PATH=/opt/b1/bin -w /opt/b1/bin \
  --entrypoint /opt/b1/bin/llama-server "$IMG" \
  -m "$R/ollama/$M" --no-webui --offline "$@" --host 0.0.0.0 --port 8091 >/dev/null || exit 1
for i in $(seq 900); do
  curl -sf http://127.0.0.1:8091/health >/dev/null && { echo "b9-srv up after ${i}s, VRAM $(awk '{printf "%d", $1/1048576}' /sys/class/drm/card1/device/mem_info_vram_used) MiB"; exit 0; }
  docker ps -q -f name=^b9-srv$ | grep -q . || { echo "b9-srv exited"; docker logs b9-srv 2>&1 | tail -20; docker logs b9-srv > "$OUT/srv-$L.log" 2>&1; docker rm -f b9-srv >/dev/null 2>&1; exit 1; }
  sleep 1
done
echo "b9-srv not healthy"; docker logs b9-srv > "$OUT/srv-$L.log" 2>&1; docker rm -f b9-srv >/dev/null; exit 1
