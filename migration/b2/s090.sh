#!/bin/bash
# Patch 090 (projector memory in the fit target) and 132 (fp16 projector GEMMs): llama-server with Qwen3.5 4B and its
# F16 vision projector, fit target and layer placement from the trace log, one 1080p image request, VRAM sampled
# every 0.2 s; B1 image against B2, projector on the card and on the CPU.
. "$(dirname "$0")/lib.sh"
M=$R/ollama/import/qwen3.5-4b-heretic
mkdir -p $OUT/v090
. $LLAMA_TREE/container-args.sh; gfx803_gpu_args
export GFX803_ARGS_STR="${GFX803_ARGS[*]}" M
one() {  # label image [server args]
  local l=$1 img=$2; shift 2
  echo "vram before $(vram) MiB, load $(cut -d' ' -f1-3 /proc/loadavg)"
  # shellcheck disable=SC2086
  docker run -d --rm --name b2s-v090 $GFX803_ARGS_STR -e LD_LIBRARY_PATH=/opt/b1/bin -p 127.0.0.1:8094:8094 \
    -v $M:$M:ro -w /opt/b1/bin --entrypoint /opt/b1/bin/llama-server "$img" \
    -m $M/Qwen3.5-4B-heretic-Q5_K_M.gguf --mmproj $M/mmproj-F16.gguf -c 8192 -np 1 -fa on --host 0.0.0.0 --port 8094 \
    -lv 5 "$@" >/dev/null
  for _ in $(seq 300); do curl -sf http://127.0.0.1:8094/health >/dev/null && break; sleep 1; done
  local peak=0 v
  ( while sleep 0.2; do echo "$(vram)"; done ) > $OUT/v090/$l.vram & local sp=$!
  python3 $H/vision.py 8094 $B/img/shapes-1080p.png $OUT/v090/$l.json
  kill $sp
  docker logs b2s-v090 > $OUT/v090/$l.srv.log 2>&1
  docker rm -f b2s-v090 >/dev/null
  peak=$(sort -n $OUT/v090/$l.vram | tail -1)
  echo "$l: peak VRAM $peak MiB; $(grep -E 'free vs. target|adding .* fit_params_target|offloaded .* layers' $OUT/v090/$l.srv.log | tr -s ' ' | tr '\n' ';' | cut -c1-600)"
  echo "load after $(cut -d' ' -f1-3 /proc/loadavg)"
}
export -f one vram
step v090-b1-gpu 1200 bash -c 'one b1-gpu b1-ollama:b12734'
step v090-b2-gpu 1200 bash -c 'one b2-gpu b2-ollama:b12734'
step v090-b1-cpu 1200 bash -c 'one b1-cpu b1-ollama:b12734 --no-mmproj-offload'
step v090-b2-cpu 1200 bash -c 'one b2-cpu b2-ollama:b12734 --no-mmproj-offload'
