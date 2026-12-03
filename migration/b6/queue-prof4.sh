#!/bin/bash
# B6 queue: llama-server profiles of the merged image (list cache), Gemma 4 and Qwen3.6 35B, the counterpart of
# queue-prof3.sh's baseline runs.
. $LLAMA_TREE/migration/b6/lib.sh
step ps-g-m1 2400 env EXTRA_FIT=256 "$D6/profsrv.sh" g-m1s m1-ollama:b12734 /opt/b1/bin/llama-server gemma $L
step ps-q-m1 2400 env EXTRA_FIT=256 "$D6/profsrv.sh" q-m1s m1-ollama:b12734 /opt/b1/bin/llama-server q35 $L
echo "PROF4 DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
