#!/bin/bash
# s141r.sh LABEL BIN|image [FILTER]: narrowed reproducer of the 15:06 fault. test-backend-ops -o MUL_MAT_ID with the
# measurement switch B3_SKIP_IDS_MMVQ (cases with ids of -1 on ROCm0), only the cases matching FILTER (default: the
# n=3, 37-expert skipped-id case of q8_0 that failed first). BIN = a scratch build directory (its libraries and
# test binary), or "image" = the B3 image's libraries with the scratch test binary. One process, run through
# gpu-step.sh with GPU_RISKY=1 by the caller.
L=$1 W=$2 F=${3:-'type_a=q8_0,type_b=f32,n_mats=37,n_used=2,b=0,m=65,n=3,k=256,m_v=0,ids_offset=0,skip=1'}
R=$REPO; B=$R/workspace/scratch/rocm10/b3; O=$B/out/r141; mkdir -p "$O"
. $LLAMA_B12973_TREE/container-args.sh; gfx803_gpu_args
if [ "$W" = image ]; then
  V=(-v "$B/bin/test-backend-ops:/opt/b3t/test-backend-ops:ro"); IMG=b3-ollama:b12734
else
  V=(-v "$W:/opt/b1/bin:ro" -v "$W/test-backend-ops:/opt/b3t/test-backend-ops:ro"); IMG=b2-ollama:b12734
fi
docker run --rm --name b9-r141-$L "${GFX803_ARGS[@]}" -e B3_SKIP_IDS_MMVQ=1 ${DENV:-} "${V[@]}" -e LD_LIBRARY_PATH=/opt/b1/bin \
  -w /opt/b1/bin --entrypoint /opt/b3t/test-backend-ops "$IMG" -o MUL_MAT_ID -b ROCm0 -p "$F" > "$O/$L.log" 2>&1
rc=$?
sed 's/\x1b\[[0-9;]*m//g' "$O/$L.log" | grep -E 'MUL_MAT_ID\(|tests passed|fault|Memory' | grep -v 'not supported' | head -20
exit $rc
