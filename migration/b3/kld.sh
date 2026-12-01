#!/bin/bash
# kld.sh LABEL MODEL TEXT CHUNKS base|gpubase|gpu [extra llama-perplexity args]
# migration/b2/kld.sh with the B3 build (BIN; none = the image's own) mounted over the image's /opt/b1/bin and the hot
# lists at /moe-hot.
# Same settings as migration/b1/kld.sh (2048-token chunks, 8 threads, LLAMA_ARG_FIT_TARGET=FITT, default 1400).
#   base     CPU only (-dev none), writes REF/<LABEL>.bin
#   gpubase  on the card, writes REF/<LABEL>.bin (the card's own log-probabilities, for per-token comparison)
#   gpu      compares against REF/<BASE>.bin (BASE defaults to LABEL with -gpu* stripped)
# REF defaults to B1's references, IMG to the B2 image. Output OUT/kld-LABEL.txt and one summary line.
set -uo pipefail
L=$1 M=$2 TXT=$(realpath "$3") CH=$4 MODE=$5; shift 5
R=$REPO; B=$R/workspace/scratch/rocm10/b3
OUT=${OUT:-$B/out}; REF=${REF:-$R/workspace/scratch/rocm10/b1/ref}; IMG=${IMG:-b2-ollama:b12734}; BIN=${BIN:-$B/bin}
mkdir -p "$OUT" "$REF"
case $MODE in
  base)    A=(--kl-divergence-base "$REF/$L.bin" -dev none -ngl 0) ;;
  gpubase) A=(--kl-divergence-base "$REF/$L.bin") ;;
  gpu)     A=(--kl-divergence-base "$REF/${BASE:-${L%%-gpu*}}.bin" --kl-divergence) ;;
esac
. $LLAMA_TREE/container-args.sh; gfx803_gpu_args
V=(); [ "$BIN" != none ] && V=(-v "$BIN:/opt/b1/bin:ro")
docker run --rm --name "${NAMEPFX:-b3s}-kld-$$" "${GFX803_ARGS[@]}" -e LD_LIBRARY_PATH=/opt/b1/bin -e LLAMA_ARG_FIT_TARGET=${FITT:-1400} \
  ${DENV:-} -v "$R/ollama:$R/ollama:ro" -v "$R/ollama/moe-hot:/moe-hot:ro" "${V[@]}" -v "$(dirname "$TXT"):/txt:ro" -v "$OUT:$OUT" -v "$REF:$REF" -w /opt/b1/bin \
  --entrypoint /opt/b1/bin/llama-perplexity "$IMG" \
  -m "$R/ollama/$M" -f "/txt/$(basename "$TXT")" -c 2048 --chunks "$CH" -t 8 "${A[@]}" "$@" > "$OUT/kld-$L.txt" 2>&1
rc=$?
echo "$L exit $rc: $(grep -E 'tokenizing the input|Final estimate|Mean +KLD|Maximum KLD|Same top|Mean PPL\(Q\) |nan' "$OUT/kld-$L.txt" | tr -s ' ' | tr '\n' ' ' | cut -c1-900)"
exit $rc
