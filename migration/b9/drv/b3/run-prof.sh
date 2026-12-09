#!/bin/bash
# run-prof.sh: where a generated token's time goes with the list cache against the fit's whole layers. rocprof's
# kernel trace (begin/end of every dispatch) over 128 generated tokens of llama-completion (Gemma 4 :64k arguments,
# start-ollama.sh's fit margin, -no-cnv, greedy, --ignore-eos); profstat.py turns it into GPU busy time and gaps per
# token. A profile, not a speed figure: the kernel times are the card's own, the gaps include the CPU splits.
export IMG=b2-ollama:b12734  # the scratch build's binaries are mounted over the image's /opt/b1/bin
. $LLAMA_B12973_TREE/migration/b9/drv/b3/lib.sh
. $LLAMA_B12973_TREE/migration/b9/drv/b3/bench-lib.sh
export BIN=${BIN:-$B/bin}
P=$OUT/prof; mkdir -p "$P"; chmod 777 "$P"; export P
prof() {  # LABEL ARGS...
  local l=$1; shift
  . $LLAMA_B12973_TREE/container-args.sh; gfx803_gpu_args
  mkdir -p "$P/$l"; chmod 777 "$P/$l"
  docker run --rm --name b9-prof "${GFX803_ARGS[@]}" -e LD_LIBRARY_PATH=/opt/b1/bin -w /opt/b1/bin -e HOME=/o \
    -e LLAMA_ARG_FIT_TARGET="$(ollama_fitt)" -v "$BIN:/opt/b1/bin:ro" -v "$P/$l:/o" -v "$R/ollama:$R/ollama:ro" \
    -v "$R/ollama/moe-hot:/moe-hot:ro" --entrypoint /opt/rocm/bin/rocprof "$IMG" --stats -o /o/run.csv \
    /opt/b1/bin/llama-completion -m "$R/ollama/$GEMMA" -c 65536 -np 1 --load-mode none -ctk q8_0 -ctv q8_0 -fa auto \
    -b 1024 -ub 1024 -t 8 -no-cnv --temp 0 --top-k 1 --ignore-eos -n 128 \
    -p "Write the opening of a short story about a lighthouse keeper who finds a message in a bottle." "$@" \
    > "$P/$l/completion.log" 2>&1
  local rc=$?
  python3 "$H/profstat.py" "$P/$l/run.csv" 128 | tee "$P/$l/profstat.txt"
  grep -aE 'eval time|MoE cache|listed experts' "$P/$l/completion.log" | tail -4
  return $rc
}
export -f prof
step prof-g-fit   2400 bash -c 'prof g-fit'
step prof-g-fixed 2400 bash -c 'prof g-fixed -cmoe --moe-cache-mib 3524 --moe-cache-cpu-share 1 --moe-cache-list /moe-hot'
step prof-g-cmoe  2400 bash -c 'prof g-cmoe -cmoe'
echo "PROF DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
