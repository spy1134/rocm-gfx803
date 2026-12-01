#!/bin/bash
# kld.sh LABEL MODEL TEXT CHUNKS BASE [extra llama-perplexity args]: KL divergence of one model on the card against
# B1's CPU reference logits (workspace/scratch/rocm10/b1/ref/BASE.bin, read only), with llama-perplexity of the
# runtime image (IMG, LIBHIP as in lib.sh). Same settings as B1's kld.sh: 2048-token chunks, 8 threads,
# LLAMA_ARG_FIT_TARGET=FITT (default 1400). Output: OUT/kld-LABEL.txt and one summary line.
set -uo pipefail
. $LLAMA_B5_TREE/migration/b5/lib.sh
L=$1 M=$2 TXT=$(realpath "$3") CH=$4 BASE=$5; shift 5
REF=$B1/ref
# shellcheck disable=SC2046,SC2086
docker run --rm --name "b5kld$$" $GFX803_ARGS_STR $(lib_mounts) -e LD_LIBRARY_PATH=/opt/b1/bin -e LLAMA_ARG_FIT_TARGET=${FITT:-1400} \
  -v "$R/ollama:$R/ollama:ro" -v "$(dirname "$TXT"):/txt:ro" -v "$OUT:$OUT" -v "$REF:$REF:ro" -w /opt/b1/bin \
  --entrypoint /opt/b1/bin/llama-perplexity "$IMG" \
  -m "$R/ollama/$M" -f "/txt/$(basename "$TXT")" -c 2048 --chunks "$CH" -t 8 --kl-divergence-base "$REF/$BASE.bin" --kl-divergence "$@" > "$OUT/kld-$L.txt" 2>&1
rc=$?
echo "$L exit $rc: $(grep -E 'tokenizing the input|Mean +KLD|Maximum KLD|Same top|Mean PPL\(Q\) |nan' "$OUT/kld-$L.txt" | tr -s ' ' | tr '\n' ' ' | cut -c1-600)"
exit $rc
