#!/bin/bash
# Step 0: layer outputs at the largest-divergence positions of chunk 2 (and quiet ones), CPU and card.
. "$(dirname "$0")/lib.sh"
P=1100,1137,1143,1162,1175,1176,1500,1800,2017,2018,2020,2044
N=l_out,attn_out,result_norm
step s0-dump1-gpu 3600 $H/tdump.sh c2-gpu gpu 2 $P $N
