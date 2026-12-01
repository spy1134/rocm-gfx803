#!/bin/bash
# Patch 090 in the layout Ollama runs llama-server in: /usr/lib/ollama/llama-server with the CPU backends beside it and
# the HIP backend added through GGML_BACKEND_PATH, so the backend registry lists the CPU first (llm/llama_server.go).
# Otherwise as s090.sh (Qwen3.5 4B, F16 projector, one 1080p image request, VRAM sampled), B1 against B2.
. "$(dirname "$0")/lib.sh"
M=$R/ollama/import/qwen3.5-4b-heretic
mkdir -p $OUT/v090o
. $LLAMA_TREE/container-args.sh; gfx803_gpu_args
export GFX803_ARGS_STR="${GFX803_ARGS[*]}" M
one() {  # label image [server args]
  local l=$1 img=$2; shift 2
  echo "vram before $(vram) MiB, load $(cut -d' ' -f1-3 /proc/loadavg)"
  # shellcheck disable=SC2086
  docker run -d --rm --name b2s-v090 $GFX803_ARGS_STR -e LD_LIBRARY_PATH=/usr/lib/ollama -e GGML_BACKEND_PATH=/usr/lib/ollama/rocm_v7_2/libggml-hip.so -p 127.0.0.1:8094:8094 \
    -v $M:$M:ro -w /usr/lib/ollama --entrypoint /usr/lib/ollama/llama-server "$img" \
    -m $M/Qwen3.5-4B-heretic-Q5_K_M.gguf --mmproj $M/mmproj-F16.gguf -c 8192 -np 1 -fa on --host 0.0.0.0 --port 8094 \
    -lv 5 "$@" >/dev/null
  for _ in $(seq 300); do curl -sf http://127.0.0.1:8094/health >/dev/null && break; sleep 1; done
  local peak=0 v
  ( while sleep 0.2; do echo "$(vram)"; done ) > $OUT/v090o/$l.vram & local sp=$!
  python3 $H/vision.py 8094 $B/img/shapes-1080p.png $OUT/v090o/$l.json
  kill $sp
  docker logs b2s-v090 > $OUT/v090o/$l.srv.log 2>&1
  docker rm -f b2s-v090 >/dev/null
  peak=$(sort -n $OUT/v090o/$l.vram | tail -1)
  echo "$l: peak VRAM $peak MiB; $(grep -E 'free vs. target|will leave|adding .* fit_params_target|offloaded .* layers|load_backend' $OUT/v090o/$l.srv.log | tr -s ' ' | tr '\n' ';' | cut -c1-600)"
  echo "load after $(cut -d' ' -f1-3 /proc/loadavg)"
}
export -f one vram
step v090o-b1-gpu 1200 bash -c 'one b1-gpu b1-ollama:b12734'
step v090o-b2-gpu 1200 bash -c 'one b2-gpu b2-ollama:b12734'
step v090o-b1-cpu 1200 bash -c 'one b1-cpu b1-ollama:b12734 --no-mmproj-offload'
step v090o-b2-cpu 1200 bash -c 'one b2-cpu b2-ollama:b12734 --no-mmproj-offload'
