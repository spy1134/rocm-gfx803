#!/bin/bash
# MIOpenDriver batch-norm backward with its own GPU-against-CPU check (-V 1) for every command in
# tools/correctness-suite/miopen/bn_bwd_driver_cmds.txt (spatial, NCHW, saved statistics -s 1 and
# recomputed ones -s 0, H*W on both sides of 4096 and of a multiple of 4).
#
#   bn_drv.sh [CMDS_FILE]
#
# A command passes when MIOpenDriver prints "verification passed" for dx, dscale and dbias and
# nothing about a failed verification or a failed kernel build. Exit code 0 only if every command
# passes.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
CMDS=${1:-$HERE/../../correctness-suite/miopen/bn_bwd_driver_cmds.txt}
export PATH=$PATH:/opt/rocm/bin
n=0; bad=0
while read -r line; do
    [ -n "$line" ] || continue
    n=$((n + 1))
    out=$(timeout 300 $line 2>&1); rc=$?
    passed=$(grep -c 'verification passed' <<< "$out")
    if [ "$rc" -eq 0 ] && [ "$passed" -eq 3 ] && ! grep -qiE 'FAILED|Code object build failed|redefinition' <<< "$out"; then
        status=OK
    else
        status=FAIL; bad=$((bad + 1))
    fi
    echo "### $line"
    grep -iE 'verification|FAILED|Code object|redefinition' <<< "$out" | sed 's/^/    /'
    echo "    -> $status (rc $rc, $passed of 3 checks passed)"
done < "$CMDS"
echo "SUMMARY: $n commands, $bad FAILED"
[ "$bad" -eq 0 ]
