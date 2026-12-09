#!/bin/bash
# B4 card queue 1: correctness of the cumulative library, then prompt speed per patch (one pass).
M=$(dirname "$(readlink -f "$0")")
B=$REPO/workspace/scratch/rocm10/b4
while pgrep -f '[s]test.sh 117' >/dev/null; do sleep 20; done
grep -q 'FAILED t-\|FAULT\|NOT RUN' $B/out/summary.txt && { echo "QUEUE1 STOPPED: correctness"; exit 1; }
$M/sstage.sh q35 b2img base 106 127 137 118 117 || exit $?
$M/sstage.sh q4b b2img base 106 127 137 117 || exit $?
$M/sstage.sh gemma base 106 118 148 || exit $?
echo "QUEUE1 DONE"
