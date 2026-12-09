# Sourced by the B8p drivers (where a MoE prompt's time goes, shipped 6.4.4 stack against B7): B7's step machinery
# (b7/lib.sh -> b6 -> m1 -> b3: workspace/gpu-step.sh with the lock, the hold and the kernel-log check; qstep waits
# for load <= 4 and no desktop session and kills the server if a session appears), the models and Ollama 0.40.19's
# arguments for their tags (b4/bench-lib.sh via b1), B7's library set mounted over the B6 image (dlib), output in
# workspace/scratch/rocm10/prompt/out.
export OUT=${OUT:-$REPO/workspace/scratch/rocm10/prompt/out}
. $LLAMA_B12973_TREE/migration/b9/drv/b7/lib.sh
D8=$LLAMA_B12973_TREE/migration/b9/drv/b8p
P8=$REPO/workspace/scratch/rocm10/prompt
B7LIB=${B7LIB:-hip2}
OLD_IMG=rocm-gfx803-ollama:latest
export D8 P8 B7LIB OLD_IMG
mkdir -p "$OUT/prof" "$OUT/bench"
