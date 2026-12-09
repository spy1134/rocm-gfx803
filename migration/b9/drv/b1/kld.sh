#!/bin/bash
# kld.sh LABEL MODEL TEXT CHUNKS base|gpu [extra llama-perplexity args]: KL divergence of one model against CPU
# reference logits with the B1 image's llama-perplexity (b12734, special-token parsing). Same settings as the
# baseline's migration/phase0/kld.sh: 2048-token chunks, 8 threads, LLAMA_ARG_FIT_TARGET=FITT (default 1400).
#   MODEL  path under $R/ollama;  TEXT file to score;  CHUNKS number of chunks
#   base   CPU only (-dev none), writes REF/<LABEL>.bin
#   gpu    compares against REF/<BASE>.bin (BASE defaults to LABEL with -gpu* stripped); REF defaults to the new
#          references in $B/ref, REF=$R/workspace/baseline-6.4.4/llm/ref selects the baseline's
# Output: OUT/kld-LABEL.txt and one summary line.
set -uo pipefail
L=$1 M=$2 TXT=$(realpath "$3") CH=$4 MODE=$5; shift 5
R=$REPO; B=$R/workspace/scratch/rocm10/b1
OUT=${OUT:-$B/out}; REF=${REF:-$B/ref}; IMG=${IMG:-b1-ollama:b12734}
mkdir -p "$OUT" "$REF"
BF=$REF/${BASE:-${L%%-gpu*}}.bin
. $LLAMA_B12973_TREE/container-args.sh; gfx803_gpu_args
if [ "$MODE" = base ]; then A=(--kl-divergence-base "$BF" -dev none -ngl 0); else A=(--kl-divergence-base "$BF" --kl-divergence); fi
docker run --rm --name "b9-b1kld-$$" "${GFX803_ARGS[@]}" -e LD_LIBRARY_PATH=/opt/b1/bin -e LLAMA_ARG_FIT_TARGET=${FITT:-1400} \
  -v "$R/ollama:$R/ollama:ro" -v "$(dirname "$TXT"):/txt:ro" -v "$OUT:$OUT" -v "$REF:$REF" -w /opt/b1/bin \
  --entrypoint /opt/b1/bin/llama-perplexity "$IMG" \
  -m "$R/ollama/$M" -f "/txt/$(basename "$TXT")" -c 2048 --chunks "$CH" -t 8 "${A[@]}" "$@" > "$OUT/kld-$L.txt" 2>&1
rc=$?
echo "$L exit $rc: $(grep -E 'MoE|moe_cache|tokenizing the input|Final estimate|Mean +KLD|Maximum KLD|99.9% +KLD|Same top|Mean PPL\(Q\) |nan' "$OUT/kld-$L.txt" | tr -s ' ' | tr '\n' ' ' | cut -c1-900)"
exit $rc
