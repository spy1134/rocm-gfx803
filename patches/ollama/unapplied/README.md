# Patches that are kept but not built

`109-sched-batched-host-copies.patch` batches the device-to-host copies of the inputs of CPU-side splits in
llama.cpp's graph scheduler. It is not applied by `Dockerfile-Ollama`.

Why: the scheduler lives in `libggml-base`, so a scheduler patch only takes effect when it is applied before
the CPU build (see `llama-cpp-sched/`). With this patch in the scheduler and `HSA_ENABLE_SDMA=1` (the image
default), decoding a MoE model with the experts in host memory ends in `amdgpu: ring sdma0 timeout` and a
BACO reset of the GPU. The same decode passes on the scheduler without the patch, and with the patch
when SDMA is off. It also gave no measurable decode speedup (Qwen3.6 35B-A3B, 28 to 31 tokens/s with and
without it). The timeout is the SDMA engine hang described in docs/FINDINGS.md, section 3,
which the image now avoids with `ROC_CPU_WAIT_FOR_SIGNAL=1`; this patch has not been run with that setting.

`120-gdn-decode-gates.patch`, `121-gdn-gated-norm-q8_1.patch`, `123-gdn-qk-norm-pair.patch`,
`124-kv-hadamard-fold.patch`, `125-attn-gate-strided.patch` and `134-gdn-decode-cols-per-wave.patch` are
one-token fusions and a decode-kernel change written for llama.cpp b11232 (Ollama v0.35.1), each with its
measurements in its header. They have no port to b12973, the llama.cpp that `Dockerfile-Ollama` builds; 120
was built on 114, whose recurrent-state read b12973 now does itself. Each needs a port and a new measurement
before it can go back into `../llama-cpp/`.

`163-164-test-cases.patch` adds the test-backend-ops cases for patches 163 and 164 (the fused end of a Gemma 4
MoE layer, and the norms that read its attention output). The kernels themselves are in `../llama-cpp/`; the
cases are kept here because the measured image was built without them. Its header says how to fold them in.

`176-177-test-cases.patch` adds the test-backend-ops cases for patches 176 and 177 (mat-vec fusions at 2-4
columns, and the paired dot products in the multi-token MoE expert kernel). The kernels are in `../llama-cpp/`;
the cases are kept here for the same reason as 163-164's, and its header says how to fold them in.

`181-182-test-cases.patch` adds the test-backend-ops cases for patches 181 and 182 (the per-type token threshold
of the grouped fp32 MoE GEMM, and dense products on the same tiles). The kernels are in `../llama-cpp/`; the cases
are kept here for the same reason as 163-164's, and its header says how to fold them in.

`193-194-test-cases.patch` adds the test-backend-ops cases for patches 193 and 194 (quantized MUL_MAT_ID with
skipped slots, id -1, at 5 to 100 tokens on the MMQ and fp32-tile paths). The kernels are in `../llama-cpp/`;
the cases are kept here for the same reason as 163-164's. They run only with `GGML_TBO_SKIPIDS=1`, and only
on a build with 193: without it the skipped slots make the matmul read rows chosen by stale memory.
