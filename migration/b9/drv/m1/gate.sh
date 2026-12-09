#!/bin/bash
# gate.sh check|risky|speed: the M1 gate on the merged image (m1-ollama:b12734, its own binaries).
#   check  test-backend-ops (every op, in four op groups so other jobs get the card between them) and the KL
#          divergence runs; correctness only, so they may run under host load and beside a desktop session (the KL
#          runs then add the desktop's VRAM to their fit target)
#   risky  GPU_RISKY=1 sets, headless only: MUL_MAT_ID with expert ids of -1 on the card (B3_SKIP_IDS_MMVQ=1, the
#          image's own test binary) and FLASH_ATTN_EXT with every 7th query row fully masked (TBO_MASKED_ROWS=7,
#          with the gfx803 attention cases, GGML_TBO_GCN4=eval)
#   speed  llmbench end to end, headless and at load <= 4 (qstep): Gemma 4 and Qwen3.6 35B with the hot lists and the
#          fit sizing the cache (B3's auto runs: start-ollama.sh's margin + 256 MiB), the dense model (Qwen3.5 9B,
#          whole on the card) plain and with its MTP head drafting one token at llama-server's default fit target, as
#          the 6.4.4 reference (phase0/llm9b.sh on the rocm10.2 branch); each with the card's VRAM sampled for the peak.
# TAG (default m1) ends the KL output labels; IMG and OUT (m1/lib.sh) select the image and the output directory.
# Every step goes through workspace/gpu-step.sh (b3/lib.sh's step); a step with a .done marker in OUT is skipped.
. $LLAMA_B12973_TREE/migration/b9/drv/m1/lib.sh
MODE=${1:?usage: gate.sh check|risky|speed}
echo "$(date -Is) gate.sh $MODE: image $IMG $(imgid "$IMG")" >> "$SUM"
# shellcheck disable=SC2086
case $MODE in
check)
  for g in 1:'^[A-E]' 2:'^F' 3:'^[G-M]' 4:'^[N-Z]'; do
    GPU_HEAVY=0 step tbo-all-${g%%:*} 7200 bash -c 'tbo "$1" -- -b ROCm0 -o "$2"' _ all-${g%%:*} "${g#*:}"
  done
  export FIT_PLUS_DESKTOP=1
  step kld-g-ub1-old 5400 env FITT=2200 BASE=gemma-chat REF=$OLDREF $K gemma-chat-gpu-ub1-old-${TAG:-m1} $GEMMA $T/chat-text.txt 6 gpu -b 2048 -ub 1 $L
  step kld-g-ub1     5400 env FITT=2200 BASE=gemma-chat $K gemma-chat-gpu-ub1-${TAG:-m1} $GEMMA $T/chat-text.txt 6 gpu -b 2048 -ub 1 $L
  step kld-g-def     3600 env FITT=2200 BASE=gemma-chat $K gemma-chat-gpu-${TAG:-m1} $GEMMA $T/chat-text.txt 6 gpu $L
  step kld-q-ub1     3600 env BASE=q35-text $K q35-text-gpu-ub1-${TAG:-m1} $Q35 $T/kld-text.txt 2 gpu -b 2048 -ub 1 $L
  step kld-q-def     3600 env BASE=q35-text $K q35-text-gpu-${TAG:-m1} $Q35 $T/kld-text.txt 2 gpu $L
  # the dense model against the b12734 CPU logits (written by the first gate or q9/run.sh that finds them missing)
  # and against the b11232 CPU logits that the 6.4.4 reference figures were measured against (OLDREF)
  [ -s "$NEWREF/q9-text.bin" ] || step kld-q9-base 3600 $K q9-text $Q9 $T/kld-text.txt 2 base
  step kld-q9-def     3600 env BASE=q9-text $K q9-text-gpu-${TAG:-m1} $Q9 $T/kld-text.txt 2 gpu
  step kld-q9-ub2     3600 env BASE=q9-text $K q9-text-gpu-ub2-${TAG:-m1} $Q9 $T/kld-text.txt 2 gpu -ub 2
  step kld-q9-def-old 3600 env BASE=q9-text REF=$OLDREF $K q9-text-gpu-old-${TAG:-m1} $Q9 $T/kld-text.txt 2 gpu
  step kld-q9-ub2-old 3600 env BASE=q9-text REF=$OLDREF $K q9-text-gpu-ub2-old-${TAG:-m1} $Q9 $T/kld-text.txt 2 gpu -ub 2
  # q8_0 cache in one-token batches: the gfx803 decode kernels (102, 144) take only a q8_0 cache.
  step kld-q8-q-ub1   3600 env BASE=q35-text $K q8-q35-text-gpu-ub1-${TAG:-m1} $Q35 $T/kld-text.txt 2 gpu -ctk q8_0 -ctv q8_0 -b 2048 -ub 1 $L
  step kld-q8-g-ub1   7200 env FITT=2200 BASE=gemma-chat $K q8-gemma-chat-gpu-ub1-${TAG:-m1} $GEMMA $T/chat-text.txt 6 gpu -ctk q8_0 -ctv q8_0 -b 2048 -ub 1 $L
  step kld-q8-q9-ub1  5400 env BASE=q9-text $K q8-q9-text-gpu-ub1-${TAG:-m1} $Q9 $T/kld-text.txt 2 gpu -ctk q8_0 -ctv q8_0 -b 2048 -ub 1
  ;;
risky)
  desktop_up && { echo "$(date +%T) NOT RUN risky set: a desktop session is up" | tee -a "$SUM"; exit 75; }
  GPU_RISKY=1 step skipids 3600 bash -c 'tbo skipids -e B3_SKIP_IDS_MMVQ=1 -- -b ROCm0 -o MUL_MAT_ID'
  GPU_RISKY=1 step masked 7200 bash -c 'tbo masked -e TBO_MASKED_ROWS=7 -e GGML_TBO_GCN4=eval -- -b ROCm0 -o FLASH_ATTN_EXT'
  ;;
speed)
  qstep sp-g     5400 bash -c 'benchm "$@"' _ sp-g 256 ollama+256 $GEMMA $GEMMA_ARGS $L
  qstep sp-q     5400 bash -c 'benchm "$@"' _ sp-q 256 ollama+256 $Q35 $Q35_ARGS $L
  qstep sp-q9      3600 bash -c 'benchm "$@"' _ sp-q9 200 none $Q9 $Q9_ARGS
  qstep sp-q9mtp1  3600 bash -c 'benchm "$@"' _ sp-q9mtp1 200 none $Q9 $Q9_ARGS $Q9_MTP
  ;;
esac
echo "$(date -Is) GATE $MODE DONE: $FAILS step(s) FAILED" | tee -a "$SUM"
