# Sourced by the M1 drivers: B3's step machinery (lib.sh, bench-lib.sh: the lock, hold and kernel-log checks of
# workspace/gpu-step.sh, server container b9-srv, KL divergence through b3/kld.sh) pointed at the merged image and the
# M1 scratch directory, with the image's own binaries (BIN=none).
export IMG=${IMG:-m1-ollama:b12734} BIN=none
export OUT=${OUT:-$REPO/workspace/scratch/rocm10/m1/out}
. $LLAMA_B12973_TREE/migration/b9/drv/b3/lib.sh
. $LLAMA_B12973_TREE/migration/b9/drv/b3/bench-lib.sh
M1=$LLAMA_B12973_TREE/migration/b9/drv/m1
K=$H/kld.sh
T=$R/workspace/baseline-6.4.4/llm/texts
OLDREF=$R/workspace/baseline-6.4.4/llm/ref
# b3/kld.sh's default reference directory: CPU logits of the b12734 build (B1's for Gemma 4 and Qwen3.6 35B).
NEWREF=$R/workspace/scratch/rocm10/b1/ref
L="--moe-cache-cpu-share 1 --moe-cache-list $HOT"
export M1 K T OLDREF NEWREF L
# tbo LABEL ENV... -- ARGS...: the image's own test-backend-ops, ROCm0 against the CPU; the full log in OUT.
tbo() {
  local l=$1 e=(); shift
  while [ "$1" != -- ]; do e+=("$1"); shift; done; shift
  . $LLAMA_B12973_TREE/container-args.sh; gfx803_gpu_args
  echo "image $IMG $(imgid "$IMG"), env ${e[*]}"
  docker run --rm --name b9-tbo-$l "${GFX803_ARGS[@]}" "${e[@]}" -e LD_LIBRARY_PATH=/opt/b1/bin -w /opt/b1/bin \
    --entrypoint /opt/b1/bin/test-backend-ops "$IMG" "$@" > "$OUT/tbo-$l.full.log" 2>&1
  local rc=$?
  sed 's/\x1b\[[0-9;]*m//g' "$OUT/tbo-$l.full.log" | grep -E 'tests passed|FAIL' | grep -v 'not supported' | tail -30
  grep -q 'tests passed' "$OUT/tbo-$l.full.log" || return 1
  return $rc
}
# benchm LABEL NPRED FITT MODEL ARGS...: B3's bench3 with a fixed fit target (a number), start-ollama.sh's margin
# plus N ("ollama+N") or llama-server's default ("none"), and the card's VRAM sampled every half second for the peak
# (OUT/vram-LABEL.txt).
benchm() {
  local l=$1 n=$2 ft=$3 m=$4; shift 4
  rm -f "$OUT/vram-$l.txt"; "$M1/vrampeak.sh" "$OUT/vram-$l.txt" & local vp=$!
  local rc
  if [[ $ft = ollama+* ]]; then
    FITT_EXTRA=${ft#ollama+} bench3 "$l" "$n" "$m" "$@"; rc=$?
  elif [ "$ft" = none ]; then
    FITT_NONE=1 bench3 "$l" "$n" "$m" "$@"; rc=$?
  else
    ollama_fitt() { echo "$ft"; }; export -f ollama_fitt
    FITT_EXTRA=0 bench3 "$l" "$n" "$m" "$@"; rc=$?
  fi
  kill $vp
  echo "peak VRAM during the step: $(tail -1 "$OUT/vram-$l.txt" | cut -d' ' -f2) MiB at $(tail -1 "$OUT/vram-$l.txt" | cut -d' ' -f1)"
  grep -aE 'draft acceptance|out of memory' "$OUT/srv-$l.log" | tail -3
  return $rc
}
export -f tbo benchm
