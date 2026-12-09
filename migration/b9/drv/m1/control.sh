#!/bin/bash
# control.sh: the masked-row set of gate.sh risky with B4's library (b4-ollama:b12734: 138's combine fix only, no
# guards in the vector, tile and decode kernels, no gfx803 attention kernels) mounted over the merged image's, to
# show what the guards change. GPU_RISKY=1, headless only.
. $LLAMA_B12973_TREE/migration/b9/drv/m1/lib.sh
desktop_up && { echo "$(date +%T) NOT RUN control: a desktop session is up" | tee -a "$SUM"; exit 75; }
GPU_RISKY=1 step masked-b4lib 7200 bash -c 'tbo masked-b4lib -e TBO_MASKED_ROWS=7 -e GGML_TBO_GCN4=eval \
  -v '"$B/../m1/libs/b4img/libggml-hip.so"':/opt/b1/bin/libggml-hip.so:ro -- -b ROCm0 -o FLASH_ATTN_EXT'
