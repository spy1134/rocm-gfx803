#!/bin/bash
# run-models.sh STAGE gemma|q35|vis [full|long]: model runs with one build of the HIP backend (STAGE as in
# run-stage.sh; "image" = the runtime image's own library, for runs in the B5 image with IMG=b5-ollama:b12734).
#   gemma, q35  llama-server with Ollama 0.40.19's arguments for the baseline's tags (as in B1) and llmbench.py:
#               full = greedy set + 2k and 8k prompts twice; long = one 2k and two 8k prompts (speed only)
#   vis         Qwen3.5 4B + its vision projector (head size 64 in the encoder), a 1920x1080 image twice
# TAGSUF is appended to the step and log names, for a second series of the same runs.
. $LLAMA_B5_TREE/migration/b5/lib.sh
. $LLAMA_B5_TREE/migration/b5/bench-lib.sh
STG=$1 what=$2 set=${3:-long}
case $STG in b1|image) ;; *) export LIBHIP=$B/libs/$STG/libggml-hip.so ;; esac
tag=$STG; [ "$IMG" != b1-ollama:b12734 ] && tag=$STG-$(echo "$IMG" | cut -d: -f1)
tag=$tag${TAGSUF:-}
export LB_SET=$set
case $what in
  gemma) speed_step "bench-gemma-$set-$tag" 5400 bash -c 'bench "$@"' _ "gemma-$set-$tag" 256 $GEMMA $GEMMA_ARGS ;;
  q35)   speed_step "bench-q35-$set-$tag" 5400 bash -c 'bench "$@"' _ "q35-$set-$tag" 256 $Q35 $Q35_ARGS ;;
  vis)
    vis() {
      local l=vis-$1; export FITT; FITT=$(ollama_fitt)
      echo "fit target: $FITT MiB, desktop $(desktop), VRAM before load $(vram) MiB"
      EXTRA_MOUNT="-v $B/img:/img:ro" "$H/srv.sh" "$l" import/qwen3.5-4b-heretic/Qwen3.5-4B-heretic-Q5_K_M.gguf \
        --mmproj "$R/ollama/import/qwen3.5-4b-heretic/mmproj-F16.gguf" -c 8192 -np 1 -fa on -ctk q8_0 -ctv q8_0 || return 1
      python3 "$H/vis.py" "$B/img/scene1080.png" "$l" "$OUT/bench" 2; local rc=$?
      echo "loaded: VRAM $(vram) MiB"
      "$H/srv.sh" --stop "$l"
      grep -E 'image|encod|slice|flash' "$OUT/srv-$l.log" | tail -6
      return $rc
    }
    export -f vis
    speed_step "vis-$tag" 1800 bash -c 'vis "$1"' _ "$tag" ;;
esac
