#!/bin/bash
# tools/correctness-suite/pytorch/opinfo_compare_cpu.sh with every GPU process through gpu-step.sh (GPU_HEAVY and
# GPU_RISKY pass through from the caller). Inputs: test_ops.py of the PyTorch fork and the test dependencies, from A6.
# Usage: opinfo.sh fp32|fp16 WORKDIR IMAGE. Exit 75/76 = the wrapper's stop codes (nothing more is run).
set -u
V=$1; W=$(realpath -m "$2"); IMAGE=$3
S=$(cd "$(dirname "$0")/../../tools/correctness-suite/pytorch" && pwd)
A6=$REPO/workspace/scratch/rocm10/a6
G=$REPO/workspace/gpu-step.sh
mkdir -p "$W/src" "$W/out"
[ -s "$W/src/test_ops.py" ] || cp $A6/pytorch/test/test_ops.py "$W/src/"
[ -d "$W/deps/expecttest" ] || cp -a $A6/gate1/opinfo/deps "$W/"
gpu=(--device=/dev/kfd --device=/dev/dri --group-add video)
for gid in $(stat -c %g /dev/kfd /dev/dri/renderD* | sort -u); do gpu+=(--group-add "$gid"); done
n=0
run() { local to=$1; shift; n=$((n+1))
  $G $((to + 60)) docker run --rm --name r2-opinfo-$$-$n "${gpu[@]}" --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -e PYTHONPATH=/w/deps -e PYTORCH_TEST_WITH_SLOW=1 -e PYTHONDONTWRITEBYTECODE=1 \
    -v "$S:/suite:ro" -v "$W:/w" --entrypoint timeout "$IMAGE" -k 10 "$to" python3 -u "$@"; }
stop() { [ $1 -eq 75 ] || [ $1 -eq 76 ] && { echo "STOP rc=$1"; exit $1; }; return 0; }
if [ "$V" = fp16 ]; then
  docker run --rm -e PYTHONPATH=/w/deps -v "$W:/w" --entrypoint python3 "$IMAGE" -c "
from torch.testing._internal.common_methods_invocations import op_db
print('\n'.join(o.formatted_name for o in op_db))" > "$W/out/fp16-ops.txt"
  : > "$W/out/fp16.txt"
  while :; do
    mapfile -t L < <(grep -vxFf <(awk '{print $2}' "$W/out/fp16.txt") "$W/out/fp16-ops.txt")
    [ ${#L[@]} -eq 0 ] && break
    run 1500 /suite/opinfo_fp16.py "${L[@]}" > "$W/out/f.tmp" 2> "$W/out/f.err"; stop $?
    grep "^RESULT" "$W/out/f.tmp" >> "$W/out/fp16.txt"
    grep -q GROUPDONE "$W/out/f.tmp" && break
    for op in "${L[@]}"; do
      grep -q "^RESULT $op " "$W/out/f.tmp" || { echo "RESULT $op DIED 0s $(tail -c 200 "$W/out/f.err" | tr '\n' ' ')" >> "$W/out/fp16.txt"; break; }
    done
  done
  awk '{print $3}' "$W/out/fp16.txt" | sort | uniq -c
  exit 0
fi
# The CUDA test class exists only in a process that sees the card.
if [ ! -s "$W/out/tests.txt" ]; then
  run 600 -c "
import sys; sys.path.insert(0, '/w/src'); import test_ops
print('\n'.join(n for n in sorted(dir(test_ops.TestCommonCUDA)) if n.startswith('test_compare_cpu_')))" > "$W/out/tests.raw"; stop $?
  grep '^test_compare_cpu_' "$W/out/tests.raw" > "$W/out/tests.txt"
fi
[ -s "$W/out/tests.txt" ] || { echo "no tests listed"; exit 1; }
# Resumable: tests with a result are not run again. 100 tests per process keeps the number of lock waits low.
touch "$W/out/results.txt"
mapfile -t T < <(grep -vxFf <(awk '{print $2}' "$W/out/results.txt") "$W/out/tests.txt")
for ((i = 0; i < ${#T[@]}; i += 100)); do
  Gr=("${T[@]:i:100}")
  run 1500 /suite/opinfo_group.py "${Gr[@]}" > "$W/out/g.tmp" 2> "$W/out/g.err"; stop $?
  grep "^RESULT" "$W/out/g.tmp" >> "$W/out/results.txt"
  if ! grep -q GROUPDONE "$W/out/g.tmp"; then
    for t in "${Gr[@]}"; do
      grep -q "^RESULT $t " "$W/out/results.txt" && continue
      run 600 /suite/opinfo_group.py "$t" > "$W/out/s.tmp" 2> "$W/out/s.err"; stop $?
      if grep -q "^RESULT" "$W/out/s.tmp"; then grep "^RESULT" "$W/out/s.tmp" >> "$W/out/results.txt"
      else echo "RESULT $t DIED 0s $(tail -c 300 "$W/out/s.err" | tr '\n' ' ')" >> "$W/out/results.txt"; fi
    done
  fi
done
awk '{print $3}' "$W/out/results.txt" | sort | uniq -c
