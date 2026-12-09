#!/bin/bash
# kld.sh LABEL MODEL TEXT CHUNKS base|gpu [extra llama-perplexity args]: KL divergence of one model against CPU
# reference logits, with the Ollama image's own libraries (KBIN: the image's /usr/lib/ollama libraries plus a
# llama-perplexity built from the same tree that tokenizes with parse_special, so the chat turns of a chat-format text
# keep their control tokens). base = no GPU device, writes REF/<LABEL-of-base>.bin; gpu = compares against it.
#   MODEL  path under DATA_ROOT/ollama (import/... or models/blobs/...)
#   TEXT   file to score; CHUNKS chunks of 2048 tokens
#   BASE=name of the reference file in REF (default: LABEL with -gpu*/-hot* stripped)
# Output: OUT/kld-LABEL.txt; one summary line on stdout.
set -uo pipefail
L=$1 M=$2 TXT=$(realpath "$3") CH=$4 MODE=$5; shift 5
R=${DATA_ROOT:-$REPO}
OUT=${OUT:-$R/workspace/baseline-6.4.4/llm}; KBIN=${KBIN:-$OUT/kbin}; REF=${REF:-$OUT/ref}
IMG=${IMG:-rocm-gfx803-ollama:latest}
mkdir -p "$OUT" "$REF"
BF=$REF/${BASE:-${L%%-gpu*}}.bin
. $R/container-args.sh; gfx803_gpu_args
if [ "$MODE" = base ]; then A=(--kl-divergence-base "$BF" -dev none -ngl 0); else A=(--kl-divergence-base "$BF" --kl-divergence); fi
timeout 7200 docker run --rm "${GFX803_ARGS[@]}" -e LD_LIBRARY_PATH=$KBIN -e LLAMA_ARG_FIT_TARGET=${FITT:-1400} \
  -e GGML_CUDA_DISABLE_GRAPHS=1 -v "$R/ollama:$R/ollama:ro" -v "$KBIN:$KBIN:ro" -v "$(dirname "$TXT"):/txt:ro" -v "$OUT:$OUT" \
  --entrypoint $KBIN/llama-perplexity "$IMG" \
  -m "$R/ollama/$M" -f "/txt/$(basename "$TXT")" -c 2048 --chunks "$CH" -t 8 "${A[@]}" "$@" > "$OUT/kld-$L.txt" 2>&1
rc=$?
echo "$L exit $rc: $(grep -E 'MoE experts in system|tokenizing the input|Final estimate|Mean +KLD|Maximum KLD|99.9% +KLD|Same top|Mean PPL\(Q\) ' "$OUT/kld-$L.txt" | tr -s ' ' | tr '\n' ' ')"
exit $rc
