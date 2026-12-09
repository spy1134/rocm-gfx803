#!/bin/bash
# q4prof.sh TAG [extra args]: q4.sh's server under rocprofv3 (kernel + memory copy traces), client sets
# pp1,pause,gen,pause, then q4prof.py splits the trace at the idle pauses and lists the kernels by time per phase.
# PMODEL (a path under ollama/) traces another model with the same client. Output OUT/prof-TAG/. Run inside gpu-step.sh.
R=$REPO; MD=$R/ollama/import; W=$LLAMA_B12973_TREE/migration/b9
IMG=${IMG:-b9-ollama:b12973-r5}; OUT=${OUT:-$R/workspace/scratch/rocm10/b9/q4}; TAG=$1; shift
M=/m/qwen4-35b-a3b-uncensored/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf; [ -n "$PMODEL" ] && M=/om/$PMODEL
O=$OUT/prof-$TAG; mkdir -p "$O"; rm -f "$O/stop"
. $LLAMA_B12973_TREE/container-args.sh; gfx803_gpu_args
docker rm -f b9-q4-prof >/dev/null 2>&1
docker run -d --name b9-q4-prof "${GFX803_ARGS[@]}" --network host -v "$O:/o" -v "$MD:/m:ro" -v "$R/ollama:/om:ro" -v "$W/drv/b8p:/d:ro" \
  -e LD_LIBRARY_PATH=/opt/b1/bin -w /opt/b1/bin --entrypoint /bin/bash "$IMG" /d/in-prof3.sh /opt/b1/bin/llama-server \
  -m $M --jinja -c ${CTX:-8192} -np 1 --port 8095 --host 127.0.0.1 -t 8 --no-webui --temp 0 -fa on -lm none -lzm off \
  "$@" >/dev/null || exit 1
alive() { [ "$(docker inspect -f '{{.State.Running}}' b9-q4-prof 2>/dev/null)" = true ]; }
for i in $(seq 600); do curl -sf -m 2 http://127.0.0.1:8095/health >/dev/null && break
  alive || { echo "SERVER GONE"; tail -5 $O/server.log; exit 1; }; sleep 2; done
curl -sf -m 2 http://127.0.0.1:8095/health >/dev/null || { echo "NOT READY"; docker rm -f b9-q4-prof; exit 1; }
python3 -I $W/q4ask.py "$O/ask" 8095 pause,pp1,pause,gen,pause; rc=$?
touch "$O/stop"
for i in $(seq 300); do alive || break; sleep 2; done
docker logs b9-q4-prof 2>&1 | tail -3; docker rm -f b9-q4-prof >/dev/null 2>&1
K=$(find "$O" -name "*kernel_trace.csv" | head -1); [ -n "$K" ] || { echo "no kernel trace"; exit 1; }
python3 -I $W/q4prof.py "$K" | tee "$O/summary.txt"
exit $rc
