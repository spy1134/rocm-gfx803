#!/bin/bash
. $LLAMA_TREE/migration/b6/lib.sh
step diag-g 1800 "$D6/diag.sh" g gemma
step diag-q 1800 "$D6/diag.sh" q q35
echo "DIAG DONE $(date -Is)" | tee -a "$SUM"
