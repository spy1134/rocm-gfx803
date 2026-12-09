#!/bin/bash
# srv.sh LABEL MODEL [llama-server args]: llama-server of the runtime image (IMG, LIBHIP as in lib.sh) as container
# b5srv on 127.0.0.1:8095, with the model (path under $R/ollama) and the given arguments; LLAMA_ARG_FIT_TARGET=$FITT
# when FITT is set. Waits until /health answers; the log goes to OUT/srv-LABEL.log when stopped (srv.sh --stop LABEL).
. $LLAMA_B5_TREE/migration/b5/lib.sh
if [ "$1" = --stop ]; then
  docker logs b5srv > "$OUT/srv-$2.log" 2>&1; docker rm -f b5srv >/dev/null 2>&1; exit 0
fi
L=$1 M=$2; shift 2
E=(); [ -n "${FITT:-}" ] && E=(-e LLAMA_ARG_FIT_TARGET=$FITT)
docker rm -f b5srv >/dev/null 2>&1
# shellcheck disable=SC2046,SC2086
docker run -d --init --name b5srv $GFX803_ARGS_STR $(lib_mounts) "${E[@]}" ${EXTRA_ENV:-} -p 127.0.0.1:8095:8095 \
  -v "$R/ollama:$R/ollama:ro" ${EXTRA_MOUNT:-} -e LD_LIBRARY_PATH=/opt/b1/bin -w /opt/b1/bin \
  --entrypoint /opt/b1/bin/llama-server "$IMG" \
  -m "$R/ollama/$M" --no-webui --offline "$@" --host 0.0.0.0 --port 8095 >/dev/null || exit 1
for i in $(seq 900); do
  curl -sf http://127.0.0.1:8095/health >/dev/null && { echo "b5srv up after ${i}s, VRAM $(vram) MiB"; exit 0; }
  docker ps -q -f name=^b5srv$ | grep -q . || { echo "b5srv exited"; docker logs b5srv 2>&1 | tail -20; docker logs b5srv > "$OUT/srv-$L.log" 2>&1; docker rm -f b5srv >/dev/null 2>&1; exit 1; }
  sleep 1
done
echo "b5srv not healthy"; docker logs b5srv > "$OUT/srv-$L.log" 2>&1; docker rm -f b5srv >/dev/null; exit 1
