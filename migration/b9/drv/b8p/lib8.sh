# Sourced by the B8p port drivers (check.sh, speed.sh): M1's step machinery (m1/lib.sh -> b3: workspace/gpu-step.sh
# with the lock, the hold and the kernel-log check; tbo, the KL tool b3/kld.sh, benchm through bench3) on a B8p image
# with its own binaries. IMG defaults to the 6.4.4-base image; OUT = workspace/scratch/rocm10/b8p/out (or out-r4).
export IMG=${IMG:-b8p-ollama:b12734}
export OUT=${OUT:-$REPO/workspace/scratch/rocm10/b8p/out}
. $LLAMA_B12973_TREE/migration/b9/drv/m1/lib.sh
mkdir -p "$OUT/bench"
OFF="-e GGML_SCHED_EXPERT_PREFETCH=0"
TWO="-e GGML_SCHED_PREFETCH_SLOTS=2"
export OFF TWO
