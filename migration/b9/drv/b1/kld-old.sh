#!/bin/bash
# kld-old.sh LABEL MODEL TEXT CHUNKS gpu [args]: the shipped image's GPU stack (IMG, libraries and llama-perplexity in
# KBIN, as the baseline's kld.sh ran them) against a reference in $B/ref (BASE=name), output OUT/kld-LABEL.txt.
set -uo pipefail
L=$1 M=$2 TXT=$(realpath "$3") CH=$4; shift 5
R=$REPO; B=$R/workspace/scratch/rocm10/b1
OUT=${OUT:-$B/out}; REF=${REF:-$B/ref}
BF=$REF/$BASE.bin
. $LLAMA_B12973_TREE/container-args.sh; gfx803_gpu_args
docker run --rm --name "b9-b1kldold-$$" "${GFX803_ARGS[@]}" -e LD_LIBRARY_PATH=$KBIN -e LLAMA_ARG_FIT_TARGET=${FITT:-1400} \
  -e GGML_CUDA_DISABLE_GRAPHS=1 -v "$R/ollama:$R/ollama:ro" -v "$KBIN:$KBIN:ro" -v "$(dirname "$TXT"):/txt:ro" \
  -v "$OUT:$OUT" -v "$REF:$REF:ro" --entrypoint $KBIN/llama-perplexity "$IMG" \
  -m "$R/ollama/$M" -f "/txt/$(basename "$TXT")" -c 2048 --chunks "$CH" -t 8 --kl-divergence-base "$BF" --kl-divergence "$@" \
  > "$OUT/kld-$L.txt" 2>&1
rc=$?
echo "$L exit $rc: $(grep -E 'Mean +KLD|Maximum KLD|99.9% +KLD|Same top|Mean PPL\(Q\) ' "$OUT/kld-$L.txt" | tr -s ' ' | tr '\n' ' ')"
exit $rc
