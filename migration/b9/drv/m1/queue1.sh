#!/bin/bash
# M1 card queue 1: the risky sets while the host is headless, then the correctness checks, then the speed set.
M=$LLAMA_B12973_TREE/migration/b9/drv/m1
"$M/gate.sh" risky; echo "risky rc=$?"
"$M/gate.sh" check; echo "check rc=$?"
"$M/gate.sh" speed; echo "speed rc=$?"
echo "QUEUE1 DONE"
