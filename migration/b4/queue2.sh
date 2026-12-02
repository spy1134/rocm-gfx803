#!/bin/bash
# B4 card queue 2 (after queue 1): op times at the patch headers' shapes, attention depth runs for 101/128.
M=$(dirname "$(readlink -f "$0")")
B=$REPO/workspace/scratch/rocm10/b4
until grep -q 'QUEUE1' $B/logs/queue1.out 2>/dev/null; do sleep 30; done
grep -q 'QUEUE1 DONE' $B/logs/queue1.out || { echo "QUEUE2 STOPPED: queue 1 did not finish"; exit 1; }
$M/sperf.sh MUL_MAT_ID base 118 148 || exit $?
$M/sperf.sh MUL_MAT base 106 127 137 || exit $?
$M/sperf.sh FLASH_ATTN_EXT 117 101 128 || exit $?
$M/sstage.sh q4bd 117 101 128 || exit $?
echo "QUEUE2 DONE"
