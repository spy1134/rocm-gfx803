#!/bin/bash
# run-tbo.sh: test-backend-ops over every op, ROCm0 against the CPU, with the B1 image's own build
# (OUT/tbo.log), then the list of failing cases (OUT/tbo-fail.txt).
. $LLAMA_B12973_TREE/migration/b9/drv/b1/lib.sh
. $LLAMA_B12973_TREE/container-args.sh; gfx803_gpu_args
export GFX803_ARGS_STR="${GFX803_ARGS[*]}"
tbo() {  # extra test-backend-ops args
  # shellcheck disable=SC2086
  docker run --rm --name b9-b1tbo $GFX803_ARGS_STR -e LD_LIBRARY_PATH=/opt/b1/bin -w /opt/b1/bin \
    --entrypoint /opt/b1/bin/test-backend-ops "$IMG" "$@"
}
export -f tbo
step tbo 10800 bash -c 'tbo test -b ROCm0'
grep -a 'FAIL' "$OUT/tbo.log" | grep -av 'Failing tests\|^\s*$' > "$OUT/tbo-fail.txt"
grep -a 'tests passed\|Backend ROCm0' "$OUT/tbo.log" | tail -3
echo "failing lines: $(wc -l < "$OUT/tbo-fail.txt")"
