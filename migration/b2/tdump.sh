#!/bin/bash
# tdump.sh LABEL cpu|gpu CHUNK POSITIONS NAMES [extra llama args]: runs tdump (tdump/tdump.cpp) on Gemma 4's chat
# text from B1's CPU reference file, with llama-perplexity's settings (2048 tokens, 8 threads, fit target FITT).
set -uo pipefail
L=$1 MODE=$2 CH=$3 POS=$4 NAMES=$5; shift 5
R=$REPO; B=$R/workspace/scratch/rocm10/b2
IMG=${IMG:-b1-ollama:b12734}
REF=${REFBIN:-$R/workspace/scratch/rocm10/b1/ref/gemma-chat.bin}
M=${MODEL:-$R/ollama/models/blobs/sha256-69d2613cfed771fb678b6abb6e4cb818cd374e805a9bc90b70a9619b8845c527}
mkdir -p $B/dump
if [ "$MODE" = cpu ]; then A=(-dev none -ngl 0); else A=(); fi
. $LLAMA_TREE/container-args.sh; gfx803_gpu_args
docker run --rm --name "${NAMEPFX:-b2x}-td-$$" "${GFX803_ARGS[@]}" -e LD_LIBRARY_PATH=/opt/b1/bin -e LLAMA_ARG_FIT_TARGET=${FITT:-2200} \
  -e TDUMP_REF=$REF -e TDUMP_CHUNK=$CH -e TDUMP_POS=$POS -e TDUMP_NAMES=$NAMES -e TDUMP_OUT=$B/dump/$L.bin ${DENV:-} \
  -v "$R/ollama:$R/ollama:ro" -v "$R/workspace/scratch/rocm10:$R/workspace/scratch/rocm10" -w /opt/b1/bin \
  --entrypoint $B/tdump/tdump "$IMG" -m "$M" -c 2048 -b 2048 -t 8 "${A[@]}" "$@" > $B/dump/$L.log 2>&1
rc=$?; echo "$L exit $rc $(ls -la $B/dump/$L.bin | awk '{print $5}') bytes; $(tail -1 $B/dump/$L.log)"; exit $rc
