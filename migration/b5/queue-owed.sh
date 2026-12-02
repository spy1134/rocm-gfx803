#!/bin/bash
# queue-owed.sh: the B5 card steps left after the gate queue, as same-session pairs.
#  1. KL divergence with a q8_0 cache in one-token batches (the decode kernels), unpatched B1 image and B5 image back
#     to back per model, with the fit margin widened by the desktop's VRAM (DESKFIT=1) so both sides place the same
#     layers and the desktop keeps its framebuffers.
#  2. Qwen3.6 35B speed: B1, the 102 library alone, the B5 image, each waiting up to QUIET_WAIT for load <= 4, fit
#     margin = desktop + 512 + FIT_EXTRA.
# Stops when a driver exits 75 or 76. Steps with a .done marker are skipped on a rerun.
cd $LLAMA_B5_TREE/migration/b5 || exit 1
I=b5-ollama:b12734
run() { "$@"; local rc=$?; if [ $rc = 75 ] || [ $rc = 76 ]; then echo "QUEUE STOP rc $rc at: $*"; exit $rc; fi; }
export DESKFIT=1
for m in q35 gemma q38; do
  run env KMODELS=$m KTAG=b1-dfit IMG=b1-ollama:b12734 ./run-gate.sh kldq8
  run env KMODELS=$m KTAG=image-dfit IMG=$I ./run-gate.sh kldq8
done
unset DESKFIT
export QUIET_WAIT=${QUIET_WAIT:-43200} FIT_EXTRA=${FIT_EXTRA:-256} TAGSUF=-q2
run ./run-models.sh b1 q35 full
run ./run-models.sh 102 q35 long
run env IMG=$I ./run-models.sh image q35 full
echo "QUEUE OWED DONE $(date -Is)"
