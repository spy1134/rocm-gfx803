#!/bin/bash
# skld.sh LIB [SET...]: KL divergence against B1's CPU references at the default batch (2048-token chunks, 512-token
# batches), with the dev library LIB (b2img, b4img: the image IMG with its own library), the streams and fit targets of B2's gate.
# Sets: q35, gemma (control-token stream), gemmaold (plain-text stream), q38. Output OUT/kld-*-LIB.txt.
. "$(dirname "$0")/lib.sh"; . "$(dirname "$0")/bench-lib.sh"
T=$R/workspace/baseline-6.4.4/llm/texts; OLDREF=$R/workspace/baseline-6.4.4/llm/ref; K=$H/kld.sh
lib=$1; shift; KL=$lib; case $lib in *img) KL= ;; esac
for s in ${*:-q35 gemma gemmaold q38}; do
  case $s in
    q35)      step kld-q35-$lib 3600 env KLIB=$KL BASE=q35-text $K q35-text-gpu-$lib $Q35 $T/kld-text.txt 2 gpu ;;
    gemma)    step kld-gemma-$lib 3600 env KLIB=$KL FITT=2200 BASE=gemma-chat $K gemma-chat-gpu-$lib $GEMMA $T/chat-text.txt 6 gpu ;;
    gemmaold) step kld-gemmaold-$lib 3600 env KLIB=$KL FITT=2200 BASE=gemma-chat REF=$OLDREF $K gemma-chat-gpu-old-$lib $GEMMA $T/chat-text.txt 6 gpu ;;
    q38)      step kld-q38-$lib 3600 env KLIB=$KL BASE=q38-text $K q38-text-gpu-$lib $Q38 $T/kld-text.txt 2 gpu ;;
  esac
done
