#!/bin/bash
# B4 card queue 7: the gate on the image b4-ollama:b12734. Full test-backend-ops, KL divergence of the four streams,
# then B1's end-to-end bench (llama-server with Ollama 0.40.19's arguments, start-ollama.sh's fit margin) for
# Gemma 4, Qwen3.6 35B and Qwen3.8 27B (plain and MTP n1), as in B1/B2.
M=$(dirname "$(readlink -f "$0")")
. "$M/lib.sh"; . "$M/bench-lib.sh"
export IMG=b4-ollama:b12734
step tbo-b4img 3600 bash -c "tbo $IMG '' test -b ROCm0" || exit $?
"$M/skld.sh" b4img || exit $?
for x in "gemma-b4 256 ollama $GEMMA $GEMMA_ARGS" "q35-b4 256 ollama $Q35 $Q35_ARGS" \
         "q38plain-b4 200 none $Q38 $Q38_ARGS" "q38mtp1-b4 200 none $Q38 $Q38_ARGS -md $MTP --spec-type draft-mtp --spec-draft-n-max 1"; do
  set -- $x; waitquiet
  step "bench-$1" 7200 bash -c 'echo "load before $(cut -d" " -f1-3 /proc/loadavg)"; bench "$@"; rc=$?; echo "load after $(cut -d" " -f1-3 /proc/loadavg)"; exit $rc' _ "$@"
done
echo "QUEUE7 DONE"
