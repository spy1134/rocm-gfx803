#!/bin/sh
# Apply gfx803-int8-gemm-rocblas-2.15.patch (the reason is in its header) to a
# PyTorch checkout and make sure it landed.
#
# Usage: gfx803-int8-gemm-rocblas-2.15.sh <PyTorch checkout>
set -eu
SRC="${1:?PyTorch checkout}"
PATCH="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)/gfx803-int8-gemm-rocblas-2.15.patch"
FILE="$SRC/aten/src/ATen/cuda/CUDABlas.cpp"
git -C "$SRC" rev-parse --is-inside-work-tree > /dev/null 2>&1 || { echo "FATAL: $SRC is not a git checkout" >&2; exit 1; }
git -C "$SRC" apply "$PATCH"
n=$(grep -c 'GFX803_INT8_GEMM_ROCBLAS_PATCH' "$FILE" || true)
[ "$n" -eq 1 ] || { echo "FATAL: $n int8 rocBLAS markers in $FILE" >&2; exit 1; }
n=$(grep -c 'int8_gemm_rocblas(' "$FILE" || true)
[ "$n" -eq 2 ] || { echo "FATAL: expected the rocBLAS int8 function and its call in $FILE, found $n" >&2; exit 1; }
echo "OK: torch._int_mm uses rocBLAS on archs outside hipBLASLt's list"
