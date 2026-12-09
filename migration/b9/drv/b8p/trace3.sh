#!/bin/bash
# trace3.sh LABEL IMG [docker -e args...]: Gemma 4 (B6/B7 gate arguments, list cache, fit margin + 256 MiB) in IMG's own
# llama-server under rocprofv3; pp.py plan p2k:0 (warm-up), p2k:1; trace in OUT/LABEL (default workspace/scratch/rocm10/b8p10/tr). INPROF=in-prof.sh uses legacy rocprof (6.4.4 image only; byte counts per copy).
l=$1 img=$2; shift 2
export OUT=${OUT:-$REPO/workspace/scratch/rocm10/b8p10/tr}
. $LLAMA_B12973_TREE/migration/b9/drv/b8p/lib8.sh >/dev/null
. $LLAMA_B12973_TREE/container-args.sh; gfx803_gpu_args
D=$LLAMA_B12973_TREE/migration/b9/drv/b8p
P=$OUT/$l; rm -rf "${P:?}"; mkdir -p "$P"; chmod 777 "$P"
ft=$(( $(ollama_fitt) + 256 ))
A=($GEMMA_ARGS $L)
echo "$l: image $img $(imgid "$img"), fit $ft, env $*, load $(cut -d' ' -f1-3 /proc/loadavg)"
docker rm -f b9-srv >/dev/null 2>&1
docker run -d --init --name b9-srv "${GFX803_ARGS[@]}" -e LD_LIBRARY_PATH=/opt/b1/bin "$@" -e HOME=/o \
  -e LLAMA_ARG_FIT_TARGET=$ft -p 127.0.0.1:8091:8091 -v "$R/ollama:$R/ollama:ro" -v "$R/ollama/moe-hot:/moe-hot:ro" \
  -v "$P:/o" -v "$D/in-prof3.sh:/in-prof3.sh:ro" -v $LLAMA_B12973_TREE/migration/b9/drv/b8p/in-prof.sh:/in-prof.sh:ro -w /o --entrypoint bash "$img" \
  /${INPROF:-in-prof3.sh} /opt/b1/bin/llama-server -m "$R/ollama/$GEMMA" "${A[@]}" -lv 4 --no-webui --host 0.0.0.0 --port 8091 \
  >/dev/null || exit 1
up=0
for i in $(seq 900); do
  curl -sf http://127.0.0.1:8091/health >/dev/null && { up=1; echo "server up after ${i}s, VRAM $(vram) MiB"; break; }
  docker ps -q -f name=^b9-srv$ | grep -q . || break
  sleep 1
done
if [ $up = 0 ]; then echo "server did not come up"; tail -20 "$P/server.log"; docker rm -f b9-srv >/dev/null 2>&1; exit 1; fi
PP_PAUSE=3 python3 $LLAMA_B12973_TREE/migration/b9/drv/b8p/pp.py "$P/pp.json" "$P/marks.txt" p2k:0,p2k:1
rc=$?
touch "$P/stop"
timeout 900 docker wait b9-srv >/dev/null
docker logs b9-srv > "$P/container.log" 2>&1; docker rm -f b9-srv >/dev/null 2>&1
grep -aE 'rocprofv3 exit|rocprof exit' "$P/container.log"
grep -aE 'prefetch|MoE cache size|large batches' "$P/server.log" | cut -c1-200 | tail -5
ls "$P"
exit $rc
