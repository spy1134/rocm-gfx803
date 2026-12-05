#!/bin/bash
# prof.sh LABEL MODEL(gemma|q35|q9) [extra llama-completion args]: rocprof's kernel trace over 128 generated
# tokens of llama-completion with the image's binaries (IMG, default m1-ollama:b12734), Ollama 0.40.19's arguments
# for the tag, greedy, --ignore-eos. MoE models run with the hot list and the fit sizing the cache at
# start-ollama.sh's margin + 256 MiB (as the speed set), Qwen3.5 9B at the default fit target. Output in
# OUT/prof/LABEL: run.csv (trace), run.stats.csv, completion.log (-lv 4: layer placement, cache lines). A profile, not
# a speed figure.
export IMG=${IMG:-m1-ollama:b12734} OUT=${OUT:-$REPO/workspace/scratch/rocm10/b6/out}
. $LLAMA_TREE/migration/m1/lib.sh
l=$1 m=$2; shift 2
case $m in
  gemma) M=$GEMMA; A="-c 65536 -np 1 --load-mode none -ctk q8_0 -ctv q8_0 -fa auto -b 1024 -ub 1024 $L"; FT=$(( $(ollama_fitt) + 256 )) ;;
  q35)   M=$Q35;   A="-c 32768 -np 1 --load-mode none -ctk q8_0 -ctv q8_0 -fa auto -b 2048 -ub 2048 $L"; FT=$(( $(ollama_fitt) + 256 )) ;;
  q9)    M=$Q9;    A="-fa on -ctk q8_0 -ctv q8_0 -c 32768 -np 1 --load-mode none"; FT= ;;
esac
P=$OUT/prof/$l; mkdir -p "$P"; chmod 777 "$P"
. $LLAMA_TREE/container-args.sh; gfx803_gpu_args
E=(); [ -n "$FT" ] && E=(-e LLAMA_ARG_FIT_TARGET="$FT")
echo "image $IMG $(imgid "$IMG"), fit target ${FT:-default}, load $(cut -d' ' -f1-3 /proc/loadavg)"
# shellcheck disable=SC2086
docker run --rm --name b3s-prof "${GFX803_ARGS[@]}" ${DENV:-} -e LD_LIBRARY_PATH=/opt/b1/bin -w /opt/b1/bin -e HOME=/o \
  "${E[@]}" -v "$P:/o" -v "$R/ollama:$R/ollama:ro" -v "$R/ollama/moe-hot:/moe-hot:ro" ${VEXTRA:-} \
  --entrypoint /opt/rocm/bin/rocprof "$IMG" --stats -o /o/run.csv \
  /opt/b1/bin/llama-completion -m "$R/ollama/$M" $A -t 8 -no-cnv --temp 0 --top-k 1 --ignore-eos -n 128 -lv 4 \
  -p "Write the opening of a short story about a lighthouse keeper who finds a message in a bottle." "$@" \
  > "$P/completion.log" 2>&1
rc=$?
grep -aE 'eval time|MoE cache|listed experts|offloaded|model buffer' "$P/completion.log" | tail -6
exit $rc
