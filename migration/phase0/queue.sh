#!/bin/bash
# queue.sh: base.sh, then llm.sh, then comfy.sh, one after another; stops when one of them stops on a GPU fault
# (exit 2). A base.sh started earlier is waited for through its summary line, never run alongside.
H=$(cd "$(dirname "$0")" && pwd); B=$REPO/workspace/baseline-6.4.4
if [ -s $B/base/summary.txt ]; then
  until grep -qE 'BASE DONE|^FAULT' $B/base/summary.txt; do sleep 20; done
fi
grep -q '^FAULT' $B/base/summary.txt && { echo "base stopped on a fault"; exit 2; }
bash $H/base.sh || exit $?
bash $H/llm.sh; rc=$?; [ $rc = 2 ] && exit 2
bash $H/comfy.sh; rc=$?
echo "QUEUE DONE rc=$rc $(date -Is)"
