#!/bin/sh
# Run a workload in a container until one attempt hangs, then read the hung waves
# and leave the process alive (see README.md for why it is not killed).
#
#   IMG=rocm-gfx803:rocm10.2 ./repro-and-capture.sh /path/in/image/to/workload [args...]
#
# Environment: IMG (image), ENGINE (docker or podman), ATTEMPTS (10), TIMEOUT (seconds
# an attempt may take before it counts as hung, 150), LOG (capture log), MOUNT
# (optional host:container[:ro] volume for the workload binary).
# Run it as yourself, not under sudo: sudo is used only for the debugfs reads.
set -u
[ $# -ge 1 ] || { echo "usage: $0 COMMAND [ARGS...]" >&2; exit 2; }
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
IMG=${IMG:-rocm-gfx803:rocm10.2}
ENGINE=${ENGINE:-docker}
ATTEMPTS=${ATTEMPTS:-10}
TIMEOUT=${TIMEOUT:-150}
LOG=${LOG:-$PWD/hangcap.log}
NAME=$(basename -- "$1" | cut -c1-15)
: > "$LOG"
i=1
while [ "$i" -le "$ATTEMPTS" ]; do
    echo "=== attempt $i $(date +%T) ===" >> "$LOG"
    out=$PWD/hangcap-attempt$i.out
    # The timeout kills only the client: the container and its hung process keep
    # running, and they are what the capture below reads.
    if [ -n "${MOUNT:-}" ]; then
        timeout --signal=KILL "$TIMEOUT" $ENGINE run --rm --device=/dev/kfd --device=/dev/dri \
            --group-add video -v "$MOUNT" "$IMG" "$@" > "$out" 2>&1
    else
        timeout --signal=KILL "$TIMEOUT" $ENGINE run --rm --device=/dev/kfd --device=/dev/dri \
            --group-add video "$IMG" "$@" > "$out" 2>&1
    fi
    rc=$?
    echo "attempt $i rc=$rc" >> "$LOG"
    sync
    i=$((i + 1))
    [ "$rc" -eq 0 ] && continue
    [ "$rc" -ne 137 ] && { echo "NOT A HANG rc=$rc" >> "$LOG"; break; }
    P=$(pgrep -x "$NAME" | head -1)
    echo "### HUNG attempt $((i - 1)) pid=$P ###" >> "$LOG"
    echo "-- waves --" >> "$LOG"
    sudo python3 "$HERE/wavescan.py" > "$PWD/wavescan.out" 2>&1
    head -40 "$PWD/wavescan.out" >> "$LOG"
    W=$(grep -m1 "^SE" "$PWD/wavescan.out" | sed "s/SE\([0-9]*\) CU\([0-9]*\) SIMD\([0-9]*\) W\([0-9]*\).*/\1 \2 \3 \4/")
    if [ -n "$W" ]; then
        echo "-- gprs of wave [$W] --" >> "$LOG"
        # shellcheck disable=SC2086  # W is four numbers
        sudo python3 "$HERE/gprdump.py" $W >> "$LOG" 2>&1
    fi
    if [ -n "$P" ]; then
        echo "-- process VA maps --" >> "$LOG"
        sudo head -60 "/proc/$P/maps" >> "$LOG" 2>&1
    fi
    sync
    break
done
echo "CAPTURE DONE" >> "$LOG"
