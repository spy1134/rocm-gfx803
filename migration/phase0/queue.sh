#!/bin/bash
# queue.sh: base.sh, then llm.sh, then comfy.sh, one after another; stops when one of them stops on a GPU fault
# (exit 2). A base.sh started earlier is waited for through its summary line, never run alongside. The final rc is
# 0 only when no stage reported a FAILED step.
H=$(cd "$(dirname "$0")" && pwd); B=$REPO/workspace/baseline-6.4.4
if [ -s $B/base/summary.txt ]; then
  until grep -qE 'BASE DONE|^FAULT' $B/base/summary.txt; do sleep 20; done
fi
grep -q '^FAULT' $B/base/summary.txt && { echo "base stopped on a fault"; exit 2; }
rc=0
bash $H/base.sh; r=$?; [ $r = 2 ] && exit 2; [ $r != 0 ] && rc=1
bash $H/llm.sh; r=$?; [ $r = 2 ] && exit 2; [ $r != 0 ] && rc=1
bash $H/comfy.sh; r=$?; [ $r = 2 ] && exit 2; [ $r != 0 ] && rc=1
echo "QUEUE DONE rc=$rc $(date -Is)"
exit $rc
