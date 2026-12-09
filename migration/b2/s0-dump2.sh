#!/bin/bash
# Step 0: per-layer tensors at the largest-divergence positions of chunk 2 (and quiet ones), CPU and card.
. "$(dirname "$0")/lib.sh"
P=1100,1137,1143,1162,1175,1176,1500,1800,2017,2018,2020,2044
N=l_out,attn_out,kqv_out,ffn_mlp,ffn_moe,ffn_moe_logits,attn_post_norm,result_norm
[ -e $OUT/s0-dump2-cpu.done ] || { $H/tdump.sh c2b-cpu cpu 2 $P $N && touch $OUT/s0-dump2-cpu.done; }
step s0-dump2-gpu 3600 $H/tdump.sh c2b-gpu gpu 2 $P $N
