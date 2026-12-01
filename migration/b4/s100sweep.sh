#!/bin/bash
# Patch 100: which MMQ tile widths spill and run slow on gfx803 in b12734's GCN table. test-backend-ops perf, MUL_MAT
# 4096 x 14336 at 128 and 512 columns, per type, with the widest tile capped at JMAX (scratch build libs/sweep,
# GGML_B4_JMAX, host side only). JMAX=128 is the unpatched selection.
. "$(dirname "$0")/lib.sh"
T='type_a=(q4_0|q5_0|q8_0|q2_K|q3_K|q4_K|q5_K|q6_K|iq4_xs),type_b=f32,m=4096,n=(128|512),k=14336,'
for j in ${JLIST:-128 64 48 40 32 24 16 8}; do
  waitquiet
  export DENV="-e GGML_B4_JMAX=$j"; step sweep-j$j 1800 bash -c "tbo b2-ollama:b12734 sweep perf -b ROCm0 -o MUL_MAT -p '$T'"
done
