#!/bin/bash
# The per-patch checks one after another (each driver takes the GPU lock per step), so this phase keeps at most
# one waiter of its own on the lock beside run-gate.sh. Waits for s138.sh to finish first.
D=$(dirname "$0"); O=$REPO/workspace/scratch/rocm10/b2/out
until grep -q "t138-b2" $O/summary.txt; do sleep 20; done
for s in s132 s090 s149 sollama sperf; do "$D/$s.sh"; done
echo "QUEUE DONE $(date -Is)" | tee -a $O/summary.txt
