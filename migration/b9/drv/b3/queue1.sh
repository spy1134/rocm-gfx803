#!/bin/bash
# queue1.sh: after s141.sh, the A/B (run-ab.sh).
S=$REPO/workspace/scratch/rocm10/b3/out/summary.txt
until grep -q 'S141 DONE' "$S" 2>/dev/null; do grep -q 'NOT RUN\|FAULT' "$S" 2>/dev/null && exit 1; sleep 10; done
grep -q 'S141 DONE.* 0 step' "$S" || { echo "s141 failed, A/B not started"; exit 1; }
exec $LLAMA_B12973_TREE/migration/b9/drv/b3/run-ab.sh
