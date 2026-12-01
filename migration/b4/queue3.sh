#!/bin/bash
# B4 card queue 3 (after queue 2): patch 100 alone and in the full set, 127/137 left out of the full set, the full
# set against B2 on every model set. Libraries: 100only = B2 + 100; 100 = every B4 patch; no137 = every patch but
# 137; no127 = every patch but 127 and 137.
M=$(dirname "$(readlink -f "$0")")
B=$REPO/workspace/scratch/rocm10/b4
until grep -q 'QUEUE2' $B/logs/queue2.out 2>/dev/null; do sleep 30; done
grep -q 'QUEUE2 DONE' $B/logs/queue2.out || { echo "QUEUE3 STOPPED: queue 2 did not finish"; exit 1; }
for l in 100 no137 no127; do [ -s $B/libs/$l/libggml-hip.so ] || { echo "QUEUE3 STOPPED: libs/$l missing"; exit 1; }; done
$M/stest.sh 100 MUL_MAT MUL_MAT_ID || exit $?
grep -q 'FAILED t-' $B/out/summary.txt && { echo "QUEUE3 STOPPED: correctness"; exit 1; }
$M/sperf.sh MUL_MAT 100only || exit $?
$M/sstage.sh q4b 100only 100 no137 no127 || exit $?
$M/sstage.sh q35 100only 100 no137 no127 || exit $?
$M/sstage.sh q35s 128 100 || exit $?
$M/sstage.sh gemma 100 || exit $?
$M/sstage.sh q38 b2img 100 || exit $?
echo "QUEUE3 DONE"
