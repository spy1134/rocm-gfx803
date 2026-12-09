#!/bin/bash
# queue-gate.sh: steps 3-5 of the B5 card plan in order (gate on the image, the image's own attention cases and perf
# set, then the model runs, unpatched and patched one after the other). Stops when a driver exits 75 or 76.
cd $LLAMA_B5_TREE/migration/b5 || exit 1
I=b5-ollama:b12734
run() { "$@"; local rc=$?; if [ $rc = 75 ] || [ $rc = 76 ]; then echo "QUEUE STOP rc $rc at: $*"; exit $rc; fi; }
run env IMG=$I ./run-gate.sh
run env IMG=$I ./run-stage.sh image
run ./run-models.sh b1 gemma full
run env IMG=$I ./run-models.sh image gemma full
run ./run-models.sh b1 q35 full
run env IMG=$I ./run-models.sh image q35 full
run ./run-models.sh b1 vis
run env IMG=$I ./run-models.sh image vis
run ./run-models.sh 102 q35 long
run ./run-models.sh 144 gemma long
run env IMG=$I KTAG=image ./run-gate.sh kldq8
run env KTAG=b1 IMG=b1-ollama:b12734 ./run-gate.sh kldq8
echo "QUEUE GATE DONE $(date -Is)"
