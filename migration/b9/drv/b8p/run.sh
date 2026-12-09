#!/bin/bash
# run.sh LABEL STACK MODEL PROF PLAN: one llama-server start, pp.py's long prompts (PLAN, see pp.py), stop.
#   STACK old = the shipped image (rocm-gfx803-ollama:latest, llama.cpp b11232 with patches 100-150), its llama-server
#               with the HIP backend Ollama loads and the hot lists (patch 140), fit target = start-ollama.sh's margin;
#         b7  = the B6 image with B7's library set (B7LIB, default hip2) mounted over its own, the MoE cache with the
#               same lists (--moe-cache-list, CPU share 1), fit target = that margin + 256 MiB (the B3/B7 bench rule).
#   MODEL gemma | q35, with Ollama 0.40.19's arguments for the baseline's tags (pinned weights, q8_0 cache, the tags'
#         batch sizes: Gemma 4 1024, Qwen3.6 35B 2048).
#   PROF 1 = under rocprof --hip-trace (in-prof.sh); the trace and server log go to OUT/prof/LABEL, then
#         pseg.py cuts it at pp.py's request marks into OUT/prof/LABEL/pseg.txt. PROF 0 = plain server.
#   EXTRA_ENV ("-e A=B ...") goes to the container, e.g. -e GGML_SCHED_EXPERT_PREFETCH=0 on the old stack.
# Container name b9-srv, so qstep's desktop watcher and step's cleanup find it. Prints "CONTENDED at start" (exit 3)
# when the load stays above 4, and "CONTENDED at end" when other processes used more than one core on average
# during an unprofiled run; qstep retries both.
. $LLAMA_B12973_TREE/migration/b9/drv/b8p/lib.sh
l=$1 st=$2 m=$3 prof=$4 plan=$5
case $m in
  gemma) M=$GEMMA; A=($GEMMA_ARGS) ;;
  q35)   M=$Q35;   A=($Q35_ARGS) ;;
  *) echo "unknown model $m"; exit 2 ;;
esac
. $LLAMA_B12973_TREE/container-args.sh; gfx803_gpu_args
V=(-v "$R/ollama:$R/ollama:ro" -v "$R/ollama/moe-hot:/moe-hot:ro")
case $st in
  old) img=$OLD_IMG; bin=/usr/lib/ollama/llama-server; ft=$(ollama_fitt)
       E=(-e LD_LIBRARY_PATH=/usr/lib/ollama/rocm_v7_2:/usr/lib/ollama -e GGML_BACKEND_PATH=/usr/lib/ollama/rocm_v7_2/libggml-hip.so
          -e LLAMA_ARG_MOE_HOT=/moe-hot) ;;
  b7)  img=b6-ollama:b12734; bin=/opt/b1/bin/llama-server; ft=$(( $(ollama_fitt) + 256 ))
       E=(-e LD_LIBRARY_PATH=/opt/b1/bin); read -ra X <<< "$(dlib "$B7LIB")"; V+=("${X[@]}"); A+=($L) ;;
  *) echo "unknown stack $st"; exit 2 ;;
esac
for t in $(seq 30); do awk '{exit !($1 > 4)}' /proc/loadavg || break; sleep 10; done
echo "$l: image $img $(imgid "$img"), stack $st${B7LIB:+ (b7 lib $B7LIB)}, model $m, fit target $ft, env ${EXTRA_ENV:-none}, load $(cut -d' ' -f1-3 /proc/loadavg)"
if awk '{exit !($1 > 4)}' /proc/loadavg; then echo "CONTENDED at start"; exit 3; fi

P=$OUT/prof/$l
docker rm -f b9-srv >/dev/null 2>&1
if [ "$prof" = 1 ]; then
  rm -rf "${P:?}"; mkdir -p "$P"; chmod 777 "$P"
  # shellcheck disable=SC2086
  docker run -d --init --name b9-srv "${GFX803_ARGS[@]}" "${E[@]}" ${EXTRA_ENV:-} -e HOME=/o -e LLAMA_ARG_FIT_TARGET=$ft \
    -p 127.0.0.1:8091:8091 "${V[@]}" -v "$P:/o" -v "$D8/in-prof.sh:/in-prof.sh:ro" -w /o --entrypoint bash "$img" \
    /in-prof.sh "$bin" -m "$R/ollama/$M" "${A[@]}" -lv 4 --no-webui --host 0.0.0.0 --port 8091 >/dev/null || exit 1
else
  # shellcheck disable=SC2086
  docker run -d --init --name b9-srv "${GFX803_ARGS[@]}" "${E[@]}" ${EXTRA_ENV:-} -e LLAMA_ARG_FIT_TARGET=$ft \
    -p 127.0.0.1:8091:8091 "${V[@]}" -w /tmp --entrypoint "$bin" "$img" \
    -m "$R/ollama/$M" "${A[@]}" -lv 4 --no-webui --host 0.0.0.0 --port 8091 >/dev/null || exit 1
fi
up=0
for i in $(seq 900); do
  curl -sf http://127.0.0.1:8091/health >/dev/null && { up=1; echo "server up after ${i}s, VRAM $(vram) MiB"; break; }
  docker ps -q -f name=^b9-srv$ | grep -q . || break
  sleep 1
done
if [ $up = 0 ]; then
  echo "server did not come up"; docker logs b9-srv 2>&1 | tail -20
  [ -e "$P/server.log" ] && tail -20 "$P/server.log"
  docker rm -f b9-srv >/dev/null 2>&1; exit 1
fi
rm -f "${OUT:?}/cpu-$l.txt"; "$H/cpusample.sh" "$OUT/cpu-$l.txt" & sp=$!
PP_PAUSE=$([ "$prof" = 1 ] && echo 3 || echo 0) python3 "$D8/pp.py" "$OUT/bench/$l.json" "$OUT/bench/$l.marks" "$plan"; rc=$?
kill $sp
echo "after the prompts: VRAM $(vram) MiB, load $(cut -d' ' -f1-3 /proc/loadavg)"
if [ "$prof" = 1 ]; then
  touch "$P/stop"
  timeout 1800 docker wait b9-srv >/dev/null
  docker logs b9-srv > "$P/container.log" 2>&1; docker rm -f b9-srv >/dev/null 2>&1
  grep -a 'rocprof exit' "$P/container.log"
  cp "$OUT/bench/$l.marks" "$P/marks.txt"
  if [ -e "$P/run.db" ]; then
    nice python3 "$D8/pseg.py" "$P/run.db" --marks "$P/marks.txt" --gap 1.5 --min 1 --ubatch > "$P/pseg.txt" 2>&1
    grep -E '^== |H2D|host blocked' "$P/pseg.txt" | grep -v piece | head -20
  else
    echo "no trace written"; rc=1
  fi
  SRVLOG=$P/server.log
else
  docker stop -t 120 b9-srv >/dev/null 2>&1; docker logs b9-srv > "$OUT/srv-$l.log" 2>&1; docker rm -f b9-srv >/dev/null 2>&1
  SRVLOG=$OUT/srv-$l.log
  foreign=$(awk '{s+=$1; n++} END {printf "%.2f", n ? s/n : 0}' "$OUT/cpu-$l.txt")
  echo "other processes' CPU during the run: mean $foreign cores"
  awk -v f="$foreign" 'BEGIN {exit !(f > 1.0)}' && echo "CONTENDED at end"
fi
grep -aE 'hot|MoE cache|listed experts|prefetch|model buffer size|compute buffer size|graph \(pp|large batches' "$SRVLOG" | cut -c1-200 | tail -12
exit $rc
