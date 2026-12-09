#!/bin/bash
# sperf.sh OPS LIB...: test-backend-ops perf with the B4 perf list (GGML_TBO_B4=perf: the shapes the B4 patch headers
# measure), ops matching the regex OPS, per library (b2img = the B2 image's own), waiting for a quiet host first.
. "$(dirname "$0")/lib.sh"
ops=$1; shift
for lib in "$@"; do
  l=$lib; [ "$lib" = b2img ] && l=
  export DENV="-v $B/libs/test-backend-ops-b4:/opt/b1/bin/test-backend-ops:ro -e GGML_TBO_B4=perf"
  waitquiet
  step "perf-$(echo "$ops" | tr -c 'A-Za-z0-9\n' _)-$lib-r${ROUND:-1}" 1800 bash -c "tbo b2-ollama:b12734 '$l' perf -b ROCm0 -o '$ops'"
done
