#!/bin/bash
# queue-fa.sh STAGE[:FILTER]...: run-stage.sh STAGE fa for each stage in order (FILTER: regex on the case
# parameters). Failing cases are listed and the queue goes on (each is judged by hand against the B1 baseline's
# failures); it stops when a stage does not finish, or at a GPU fault (run-stage.sh's step).
for a in "$@"; do
  s=${a%%:*}; FILTER=; [ "$s" != "$a" ] && FILTER=${a#*:}; export FILTER
  $LLAMA_B5_TREE/migration/b5/run-stage.sh "$s" fa
  rc=$?; [ $rc = 75 ] || [ $rc = 76 ] && { echo "QUEUE STOP: card refused or GPU message (rc $rc) at $s"; exit $rc; }
  L=$REPO/workspace/scratch/rocm10/b5/out/fa-$s.log
  grep -aq '^end ' "$L" || { echo "QUEUE STOP: $s did not finish"; exit 1; }
  grep -a 'FAIL' "$L" | grep -av 'Failing tests\|Backend ROCm0\|^.\[1;31mFAIL' | cut -c1-260
  grep -a 'tests passed' "$L" | tail -1
done
echo "QUEUE FA DONE"
