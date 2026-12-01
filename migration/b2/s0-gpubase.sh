#!/bin/bash
# Step 0: the card's own log-probabilities on Gemma 4's chat text (control-token stream), for a per-token
# comparison with B1's CPU reference.
. "$(dirname "$0")/lib.sh"
T=$R/workspace/baseline-6.4.4/llm/texts
GEMMA=models/blobs/sha256-69d2613cfed771fb678b6abb6e4cb818cd374e805a9bc90b70a9619b8845c527
step s0-gemma-gpubase 3600 env FITT=2200 REF=$B/ref $H/kld.sh gemma-chat-gpu $GEMMA $T/chat-text.txt 6 gpubase
