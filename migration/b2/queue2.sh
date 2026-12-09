#!/bin/bash
# B2: the two checks added after the first queue (Ollama with a scratch store, 090 in Ollama's layout), same rules.
# A driver that gets 75 (hold or desktop: nothing ran) or 76 (GPU message: hold set) stops the whole queue.
D=$(dirname "$0"); O=$REPO/workspace/scratch/rocm10/b2/out
for s in sollama2.sh s090o.sh s107.sh; do
  # shellcheck disable=SC2086
  "$D"/$s; rc=$?
  case $rc in 75|76) echo "QUEUE STOPPED at $s rc=$rc $(date -Is)" | tee -a $O/summary.txt; exit $rc ;; esac
done
echo "QUEUE DONE $(date -Is)" | tee -a $O/summary.txt
