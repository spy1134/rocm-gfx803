#!/bin/sh
# Build PyTorch, torchvision and torchaudio from AMD's forks for gfx803 with the
# image's compiler, as wheels for the final image.
#
# Device code built here goes through the image's clang, which must be the
# patched one (patches/llvm/): PyTorch's mixed fp16/fp32 elementwise kernels,
# torch.mode and torch.sort are wrong or fault with the stock compiler.
# prepare stops unless the compiler shows the patched code.
#
# Build flags, each read from the pinned CMake:
#   USE_FLASH_ATTENTION, USE_MEM_EFF_ATTENTION  default on for ROCm; both pull
#     in AOTriton, which has no gfx8 kernels. Scaled dot-product attention
#     then takes the math path (bmm and softmax).
#   USE_ROCM_CK_GEMM, USE_ROCM_CK_SDPA  Composable Kernel has no gfx8 support;
#     the fork turns CK GEMM off by itself for an arch outside its allowlist,
#     the flags make that explicit.
#   USE_DISTRIBUTED  a single card has no use for NCCL/RCCL process groups.
#   USE_MKLDNN  oneDNN is the CPU backend's; the CPU paths here use OpenBLAS.
# hipBLASLt is a required dependency at configure and link time even though it
# has no gfx803 kernels; PyTorch keeps gfx803 on rocBLAS at run time.
#
# Usage: build-pytorch-2.15.sh prepare | torch | vision | audio
#   prepare  check the checkouts and the compiler, apply the patches, hipify
#   torch    build the torch wheel into $WHEELS and install it into the build venv
#   vision   build the torchvision wheel (needs torch installed)
#   audio    build the torchaudio wheel (needs torch installed)
set -eu

TORCH_SRC=${TORCH_SRC:-/pytorch}
VISION_SRC=${VISION_SRC:-/vision}
AUDIO_SRC=${AUDIO_SRC:-/audio}
WHEELS=${WHEELS:-/wheels}
CORE=/opt/rocm/core-10.2
ARCH="${ROCM_ARCH:-gfx803}"
PATCHES="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
PYTORCH_COMMIT=59c089ffa3829716bd6c1347b09c5e9dd217e1d3
VISION_COMMIT=e42907033b8db78fb39fb1e6db072b7f1e0aafe8
AUDIO_COMMIT=5a0073f9485506b41f7fa9479d2019cb2a86ebca
JOBS=${BUILD_PARALLEL_LEVEL:-4}

at() { head=$(git -C "$1" rev-parse HEAD); [ "$head" = "$2" ] || { echo "FATAL: $1 is at $head, expected $2" >&2; exit 1; }; }
# The offload targets of a shared library's (compressed) device code bundles.
targets() {
    objcopy -O binary --only-section=.hip_fatbin "$1" /tmp/fatbin.bin
    "$CORE/lib/llvm/bin/clang-offload-bundler" --list --type=o --input=/tmp/fatbin.bin | grep '^hip-' | sort -u | tr '\n' ' '
    rm -f /tmp/fatbin.bin
}

case "${1:-}" in
prepare)
    at "$TORCH_SRC" "$PYTORCH_COMMIT"; at "$VISION_SRC" "$VISION_COMMIT"; at "$AUDIO_SRC" "$AUDIO_COMMIT"
    sh /patches/llvm/check-codegen-10.2.sh "$CORE/lib/llvm/bin/clang" fixed
    for p in gfx803-c10-warp-size-64-2.15 gfx803-int8-gemm-rocblas-2.15; do
        sh "$PATCHES/$p.sh" "$TORCH_SRC"
    done
    # CMake expects the .hip sources that hipify writes; the build does not run it.
    (cd "$TORCH_SRC" && python tools/amd_build/build_amd.py > /tmp/hipify.log) \
        || { tail -20 /tmp/hipify.log >&2; exit 1; }
    ;;
torch)
    mkdir -p "$WHEELS"
    cd "$TORCH_SRC"
    ulimit -s unlimited
    env USE_ROCM=1 USE_CUDA=0 ROCM_HOME=/opt/rocm ROCM_PATH=/opt/rocm PYTORCH_ROCM_ARCH="$ARCH" \
        MAX_JOBS="$JOBS" USE_CCACHE=1 USE_NINJA=1 BUILD_TEST=0 \
        USE_FLASH_ATTENTION=0 USE_MEM_EFF_ATTENTION=0 USE_ROCM_CK_GEMM=0 USE_ROCM_CK_SDPA=0 \
        USE_DISTRIBUTED=0 USE_MKLDNN=0 \
        python -m build --wheel --no-isolation --outdir "$WHEELS"
    whl=$(ls "$WHEELS"/torch-*.whl)
    rm -rf /tmp/whl && mkdir /tmp/whl && (cd /tmp/whl && python -m zipfile -e "$whl" .)
    t=$(targets /tmp/whl/torch/lib/libtorch_hip.so)
    [ "$t" = "hip-amdgcn-amd-amdhsa--$ARCH " ] || { echo "FATAL: libtorch_hip.so has device code for '$t'" >&2; exit 1; }
    rm -rf /tmp/whl
    pip install --no-cache-dir "$whl"
    ;;
vision)
    cd "$VISION_SRC"
    # The build machine has no GPU; FORCE_CUDA builds the HIP operators anyway.
    env FORCE_CUDA=1 PYTORCH_ROCM_ARCH="$ARCH" MAX_JOBS="$JOBS" \
        python -m build --wheel --no-isolation --outdir "$WHEELS"
    ;;
audio)
    cd "$AUDIO_SRC"
    env PYTORCH_ROCM_ARCH="$ARCH" MAX_JOBS="$JOBS" \
        python -m build --wheel --no-isolation --outdir "$WHEELS"
    ;;
*)
    echo "usage: $0 prepare | torch | vision | audio" >&2; exit 2
    ;;
esac
