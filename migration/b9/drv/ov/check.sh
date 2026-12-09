#!/bin/bash
# ov/check.sh TAG LIBDIR [docker -e args...]: correctness of a dev host-library set (libggml-base, libllama mounted
# over the R5 image's) against the image itself, no timing. KL divergence against the CPU (b1/ref):
#   def    default batch (512-token ubatches): the experts go through the prefetch slots (patch 154)
#   ub48   Gemma 4 with 48-token ubatches, ub64 Qwen3.6 35B with 64-token ubatches: below the prefetch threshold, the
#          router-filtered copy (the path the chat-length prompts take)
# TAG=img runs the image's own libraries (LIBDIR -) as the reference digits. Plus test-backend-ops MUL_MAT_ID.
# Results in $OVOUT/check/ (kld-*.txt, summary.txt); ends "OV CHECK DONE". NAMEPFX = container name prefix (ov).
tag=$1 lib=$2; shift 2
export IMG=${IMG:-b8pr5-ollama:b12734-r5} OUT=${OVOUT:-$REPO/workspace/scratch/rocm10/ov}/check
pfx=${NAMEPFX:-b9-ov}
. $LLAMA_B12973_TREE/migration/b9/drv/b8p/lib8.sh
export NAMEPFX=$pfx  # lib8.sh (through b3/lib.sh) sets its own
X="$*"
if [ "$lib" != - ]; then
  for f in libggml-base.so.1.0.0 libllama.so.1.0.0; do X="$X -v $lib/$f:/opt/b1/bin/$f:ro"; done
fi
echo "$(date -Is) ov check $tag: image $IMG $(imgid "$IMG"), libs $lib, env $*" >> "$SUM"
ovtbo() {
  . $LLAMA_B12973_TREE/container-args.sh; gfx803_gpu_args
  # shellcheck disable=SC2086
  docker run --rm --name $NAMEPFX-tbo-$tag "${GFX803_ARGS[@]}" $X -e LD_LIBRARY_PATH=/opt/b1/bin -w /opt/b1/bin \
    --entrypoint /opt/b1/bin/test-backend-ops "$IMG" -b ROCm0 -o MUL_MAT_ID > "$OUT/tbo-mmid-$tag.full.log" 2>&1
  local rc=$?
  sed 's/\x1b\[[0-9;]*m//g' "$OUT/tbo-mmid-$tag.full.log" | grep -E 'tests passed|FAIL' | grep -v 'not supported' | tail -5
  grep -q 'tests passed' "$OUT/tbo-mmid-$tag.full.log" || return 1
  return $rc
}
export -f ovtbo; export X tag
# shellcheck disable=SC2086
{
GPU_HEAVY=0 step tbo-mmid-$tag 7200 bash -c ovtbo
step kld-g-def-$tag  3600 env FITT=2200 BASE=gemma-chat DENV="$X" $K gemma-chat-gpu-ov-def-$tag $GEMMA $T/chat-text.txt 6 gpu $L
step kld-q-def-$tag  3600 env BASE=q35-text DENV="$X" $K q35-text-gpu-ov-def-$tag $Q35 $T/kld-text.txt 2 gpu $L
step kld-g-ub48-$tag 5400 env FITT=2200 BASE=gemma-chat DENV="$X" $K gemma-chat-gpu-ov-ub48-$tag $GEMMA $T/chat-text.txt 6 gpu -ub 48 $L
step kld-q-ub64-$tag 5400 env BASE=q35-text DENV="$X" $K q35-text-gpu-ov-ub64-$tag $Q35 $T/kld-text.txt 2 gpu -ub 64 $L
}
echo "OV CHECK DONE $tag $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
