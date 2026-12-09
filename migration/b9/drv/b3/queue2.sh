#!/bin/bash
# queue2.sh: s141.sh, then the A/B (run-ab.sh) only if every MUL_MAT_ID case passed on the card.
O=$REPO/workspace/scratch/rocm10/b3/out
H=$LLAMA_B12973_TREE/migration/b9/drv/b3
"$H/s141.sh" || exit 1
grep -q 'S141B DONE.* 0 step' "$O/summary.txt" || { echo "s141 failed, A/B not started"; exit 1; }
grep -q 'FAIL' "$O/t141-b3.full.log" && { echo "MUL_MAT_ID failures, A/B not started"; exit 1; }
exec "$H/run-ab.sh"
