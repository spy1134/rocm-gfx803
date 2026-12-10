#!/bin/bash
# MIOpenDriver on the 3x3, stride-1, pad-1 convolutions of conv_check16.py (14 shapes at batch 1, the
# first 3 at batch 2), each direction in its own run, verified against MIOpenDriver's CPU reference.
#
#   conv_drv.sh fp32|fp16 [DIRS] [SOLVER]
#
# DIRS is a list of MIOpenDriver -F values (default "1 2 4": forward, input gradient, weight
# gradient). SOLVER (a solver name) runs that solver alone in immediate mode (-S); without it
# MIOpenDriver runs Find and takes the fastest solution, as PyTorch does.
#
# One line per run: shape, direction, the solution that ran, the mean kernel time of 10 runs, and
# the verification result. Exit code 0 only if every run printed its "Verifies OK" line.
# MIOPEN_USER_DB_PATH and MIOPEN_CUSTOM_CACHE_DIR are honoured; set them to empty directories for a
# cold run. With LOGDIR set, the full output of each run is kept there (with MIOPEN_LOG_LEVEL=6 and
# MIOPEN_ENABLE_LOGGING_CMD=1 it is the solver trace).
set -u
TYPE=${1:?fp32 or fp16}; DIRS=${2:-1 2 4}; SOLVER=${3:-}
case "$TYPE" in fp32) SUB=conv ;; fp16) SUB=convfp16 ;; *) echo "usage: $0 fp32|fp16 [DIRS] [SOLVER]" >&2; exit 2 ;; esac
DRIVER=${MIOPEN_DRIVER:-/opt/rocm/bin/MIOpenDriver}
export MIOPEN_DRIVER_USE_GPU_REFERENCE=0
export MIOPEN_LOG_LEVEL=${MIOPEN_LOG_LEVEL:-4}

shapes="1:320:320:64:64 1:640:320:64:64 1:320:640:32:32 1:640:640:32:32 1:1280:640:32:32
1:640:1280:16:16 1:1280:1280:16:16 1:2560:1280:16:16 1:1280:1280:8:8 1:2560:1280:8:8
1:320:320:48:64 1:4:320:64:64 1:320:4:64:64 1:320:320:31:17
2:320:320:64:64 2:640:320:64:64 2:320:640:32:32"

declare -A dname=([1]=fwd [2]=bwd-data [4]=wrw)
runs=0; bad=0
declare -A sum
for F in $DIRS; do sum[$F]=0; done
for s in $shapes; do
    IFS=: read -r N C K H W <<< "$s"
    for F in $DIRS; do
        args=(-n "$N" -c "$C" -H "$H" -W "$W" -k "$K" -y 3 -x 3 -p 1 -q 1 -u 1 -v 1 -l 1 -j 1 -F "$F" -V 1 -t 1 -i 10)
        [ -n "$SOLVER" ] && args+=(-S "$SOLVER")
        out=$("$DRIVER" "$SUB" "${args[@]}" 2>&1); rc=$?
        runs=$((runs + 1))
        [ -n "${LOGDIR:-}" ] && { mkdir -p "$LOGDIR"; printf '%s\n' "$out" > "$LOGDIR/$TYPE-n$N-$C-$K-${H}x$W-F$F.log"; }
        sol=$(grep -oE 'Solution: [0-9]+/[A-Za-z0-9_]+' <<< "$out" | tail -1 | sed 's/Solution: //')
        ms=$(grep -oE 'GPU Kernel Time [A-Za-z ]+ Conv\. Elapsed: [0-9.e+-]+' <<< "$out" | tail -1 | awk '{print $NF}')
        ver=$(grep -E 'Verifies OK|FAILED' <<< "$out" | tail -1)
        if [ "$rc" -eq 0 ] && grep -q 'Verifies OK' <<< "$ver" && ! grep -qi 'nan' <<< "$ver"; then
            status=OK
            sum[$F]=$(awk -v a="${sum[$F]}" -v b="${ms:-0}" 'BEGIN{printf "%.4f", a+b}')
        else
            status=FAIL; bad=$((bad + 1))
            [ -n "$ver" ] || ver="no verification line (rc $rc): $(grep -iE 'error|fail|not applicable|no suitable' <<< "$out" | head -2 | tr '\n' ' ')"
        fi
        printf '%s N=%s %s->%s %sx%s %-8s %-34s %8s ms  %s  %s\n' "$TYPE" "$N" "$C" "$K" "$H" "$W" \
            "${dname[$F]}" "${sol:-?}" "${ms:-?}" "$status" "$(sed 's/^ *//' <<< "$ver")"
    done
done
for F in $DIRS; do echo "total ${dname[$F]} $TYPE: ${sum[$F]} ms (kernel time, mean of 10, passing runs)"; done
echo "SUMMARY: $runs runs, $bad FAILED"
[ "$bad" -eq 0 ]
