#!/bin/bash
# run-vram2.sh: is the VRAM that appears with the first requests the scratch memory of spilling kernels? The same
# Gemma 4 server as run-vram.sh's vr-g-fit, once without flash attention (f16 KV cache, since a q8_0 V cache needs
# flash attention): the attention kernels with the largest private segments (flash_attn_tile, up to 11.6 KB per lane
# in the B2 code objects) then never run.
. $LLAMA_B12973_TREE/migration/b9/drv/b3/run-vram.sh --functions-only
# shellcheck disable=SC2086
step vr-g-fit-nofa 2400 bash -c 'vr "$@"' _ vr-g-fit-nofa $GEMMA -c 65536 -np 1 --load-mode none -ctk f16 -ctv f16 -fa off -b 1024 -ub 1024
echo "VRAM2 DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
