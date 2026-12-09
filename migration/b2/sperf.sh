#!/bin/bash
# Patches 104, 105, 135: test-backend-ops perf, MUL_MAT 4096 x 14336 at 1-8 and 512 columns for the types the
# patches' headers measured (and f32, which runs mul_mat_vec_f at one column), unpatched B1 library against B2,
# alternating, two rounds. The load average at start and end of each run is in the step log.
. "$(dirname "$0")/lib.sh"
. $LLAMA_TREE/container-args.sh; gfx803_gpu_args
export GFX803_ARGS_STR="${GFX803_ARGS[*]}"
run() {  # image
  echo "load before $(cut -d' ' -f1-3 /proc/loadavg)"
  # shellcheck disable=SC2086
  docker run --rm --name b2s-perf $GFX803_ARGS_STR -e LD_LIBRARY_PATH=/opt/b1/bin -w /opt/b1/bin \
    --entrypoint /opt/b1/bin/test-backend-ops "$1" perf -b ROCm0 -o MUL_MAT \
    -p 'type_a=(f32|q4_K|q5_K|q6_K|q8_0|q2_K|q3_K|iq4_xs),type_b=f32,m=4096,n=(1|2|4|8|512),k=14336,'
  echo "load after $(cut -d' ' -f1-3 /proc/loadavg)"
}
export -f run
for r in 1 2; do
  step perf-b1-r$r 3600 bash -c 'run b1-ollama:b12734'
  step perf-b2-r$r 3600 bash -c 'run b2-ollama:b12734'
done
