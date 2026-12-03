#!/bin/bash
# profsrv.sh LABEL IMG SERVER_BIN MODEL(gemma|q35) [extra server args]: rocprof's kernel trace of llama-server in IMG
# over two 128-token greedy completions (b6/profsrv-in.sh), with the hot list and start-ollama.sh's margin (+ EXTRA_FIT
# MiB). For the 6.4.4 image (b11232, patch 140's --moe-hot) and the merged image alike. Output OUT/prof/LABEL.
. $LLAMA_TREE/migration/b6/lib.sh
l=$1 img=$2 bin=$3 m=$4; shift 4
case $m in
  gemma) M=$GEMMA; A="-c 65536 -np 1 -ctk q8_0 -ctv q8_0 -fa auto -b 1024 -ub 1024" ;;
  q35)   M=$Q35;   A="-c 32768 -np 1 -ctk q8_0 -ctv q8_0 -fa auto -b 2048 -ub 2048" ;;
esac
P=$OUT/prof/$l; mkdir -p "$P"; chmod 777 "$P"
FT=$(( $(ollama_fitt) + ${EXTRA_FIT:-0} ))
. $LLAMA_TREE/container-args.sh; gfx803_gpu_args
echo "image $img $(imgid "$img"), fit target $FT, load $(cut -d' ' -f1-3 /proc/loadavg)"
# shellcheck disable=SC2086
docker run --rm --name b3s-profsrv "${GFX803_ARGS[@]}" ${DENV:-} -e HOME=/o -e LD_LIBRARY_PATH="$(dirname "$bin")" -e LLAMA_ARG_FIT_TARGET="$FT" \
  -v "$P:/o" -v "$D6/profsrv-in.sh:/profsrv-in.sh:ro" -v "$R/ollama:$R/ollama:ro" -v "$R/ollama/moe-hot:/moe-hot:ro" \
  --entrypoint bash "$img" /profsrv-in.sh "$bin" -m "$R/ollama/$M" $A "$@" > "$P/run.out" 2>&1
rc=$?
grep -aE 'timings|rocprof exit' "$P/run.out" | cut -c1-300
grep -aE 'hot|MoE cache|listed experts' "$P/server.log" | tail -4
exit $rc
