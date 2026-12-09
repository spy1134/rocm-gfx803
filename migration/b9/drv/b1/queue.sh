#!/bin/bash
# queue.sh: after run-kld.sh has finished, the speed runs and the check-early items, in that order.
H=$LLAMA_B12973_TREE/migration/b9/drv/b1
O=$REPO/workspace/scratch/rocm10/b1/out
until grep -q '^KLD all DONE' "$O/summary.txt"; do grep -q '^FAULT' "$O/summary.txt" && exit 2; sleep 10; done
"$H/run-bench.sh" all || exit $?
"$H/run-check.sh"
echo "QUEUE DONE $(date -Is)" >> "$O/summary.txt"
