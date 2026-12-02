#!/bin/bash
# run-gate.sh: the B5 gate on the image built from Dockerfile.b5 (IMG=b5-ollama:b12734, its own libraries, no
# mounts): the full test-backend-ops run, FLASH_ATTN_EXT with the stock binary, then KL divergence against B1's CPU
# references with the settings of B1's run-kld.sh; kldq8 repeats the one-token runs with a q8_0 cache (IMG and
# KTAG=b1 give the unpatched pair; KMODELS picks some of q35 gemma q38; DESKFIT=1 as in kld.sh). Speed comparisons are separate (run-stage.sh, run-models.sh).
# Every step goes through gpu-step.sh; the driver stops when the card is refused (75) or a GPU message shows (76).
export IMG=${IMG:-b5-ollama:b12734}
. $LLAMA_B5_TREE/migration/b5/lib.sh
T=$R/workspace/baseline-6.4.4/llm/texts
GEMMA=models/blobs/sha256-69d2613cfed771fb678b6abb6e4cb818cd374e805a9bc90b70a9619b8845c527
Q35=models/blobs/sha256-ae2fb73ac0da875640269f1e65e9c7fb415b066c6d544c3eef9adb0d03f04792
Q38=import/qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_M.gguf
only=${1:-all}
if [ "$only" = all ] || [ "$only" = tbo ]; then
  step gate-tbo 10800 bash -c 'tbo test -b ROCm0'
  step gate-fa 3600 bash -c 'tbo test -b ROCm0 -o FLASH_ATTN_EXT'
  grep -a 'tests passed' "$OUT/gate-tbo.log" "$OUT/gate-fa.log"
fi
if [ "$only" = all ] || [ "$only" = kld ]; then
  step gate-kld-q35 3600 "$H/kld.sh" gate-q35 $Q35 $T/kld-text.txt 2 q35-text
  step gate-kld-q35-ub1 3600 "$H/kld.sh" gate-q35-ub1 $Q35 $T/kld-text.txt 2 q35-text -b 2048 -ub 1
  step gate-kld-gemma 3600 env FITT=2200 "$H/kld.sh" gate-gemma $GEMMA $T/chat-text.txt 6 gemma-chat
  step gate-kld-gemma-ub1 3600 env FITT=2200 "$H/kld.sh" gate-gemma-ub1 $GEMMA $T/chat-text.txt 6 gemma-chat -b 2048 -ub 1
  step gate-kld-q38 3600 "$H/kld.sh" gate-q38 $Q38 $T/kld-text.txt 2 q38-text
  step gate-kld-q38-ub2 3600 "$H/kld.sh" gate-q38-ub2 $Q38 $T/kld-text.txt 2 q38-text -ub 2
fi
# The same KL divergence with the q8_0 cache the images run with (llama-perplexity defaults to f16, which never
# reaches the q8_0 decode kernels): one-token batches, so every scored token runs the decode path.
if [ "$only" = all ] || [ "$only" = kldq8 ]; then
  t=${KTAG:-image} m=" ${KMODELS:-q35 gemma q38} "
  [[ $m = *" q35 "* ]] && step kldq8-q35-ub1-$t 3600 "$H/kld.sh" q8-q35-ub1-$t $Q35 $T/kld-text.txt 2 q35-text -ctk q8_0 -ctv q8_0 -b 2048 -ub 1
  [[ $m = *" gemma "* ]] && step kldq8-gemma-ub1-$t 7200 env FITT=2200 "$H/kld.sh" q8-gemma-ub1-$t $GEMMA $T/chat-text.txt 6 gemma-chat -ctk q8_0 -ctv q8_0 -b 2048 -ub 1
  [[ $m = *" q38 "* ]] && step kldq8-q38-ub1-$t 9000 "$H/kld.sh" q8-q38-ub1-$t $Q38 $T/kld-text.txt 2 q38-text -ctk q8_0 -ctv q8_0 -b 2048 -ub 1
fi
echo "GATE $only DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
