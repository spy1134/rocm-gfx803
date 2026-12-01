#!/bin/bash
# B2's remaining card work in order, every step through workspace/gpu-step.sh (via lib.sh's step): the rest of the
# gate's KL divergence set, then the per-patch checks. Each driver skips steps whose .done marker exists; a driver
# that gets 75 (hold or desktop: nothing ran) or 76 (GPU message: hold set) stops the whole queue.
D=$(dirname "$0"); O=$REPO/workspace/scratch/rocm10/b2/out
for s in "run-gate.sh kld" s132.sh s090.sh s149.sh sollama.sh sperf.sh; do
  # shellcheck disable=SC2086
  "$D"/$s; rc=$?
  case $rc in 75|76) echo "QUEUE STOPPED at $s rc=$rc $(date -Is)" | tee -a $O/summary.txt; exit $rc ;; esac
done
echo "QUEUE DONE $(date -Is)" | tee -a $O/summary.txt
