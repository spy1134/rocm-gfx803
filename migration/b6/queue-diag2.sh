#!/bin/bash
. $LLAMA_TREE/migration/b6/lib.sh
step diag-g2 1800 "$D6/diag.sh" g2 gemma
step diag-q2 1800 "$D6/diag.sh" q2 q35
echo "DIAG2 DONE $(date -Is)" | tee -a "$SUM"
