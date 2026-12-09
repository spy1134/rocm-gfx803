#!/bin/bash
# One check = one container = one workspace/gpu-step.sh call.
# Usage: IMG=image step.sh OUT NAME LIMIT [docker args] -- CMD...
# Log OUT/NAME.log (wrapper lines + container output), OUT/NAME.rc, one line in OUT/summary.txt; OUT/NAME.done
# once it ran (whatever its exit code), so a rerun skips it. GPU_HEAVY and GPU_RISKY pass through to gpu-step.sh.
# SPEED=1: the result is a time, so the 1-minute load must be <= 4 at start and end; the step waits up to 30 min
# for that, then runs once and marks its line "contended".
# Exit: the wrapper's code; 75 or 76 means stop all card work.
set -u
O=$1; NAME=$2; LIMIT=$3; shift 3
extra=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do extra+=("$1"); shift; done; shift
mkdir -p "$O"
[ -e "$O/$NAME.done" ] && exit 0
gpu=(--device=/dev/kfd --device=/dev/dri --group-add video)
for gid in $(stat -c %g /dev/kfd /dev/dri/renderD* | sort -u); do gpu+=(--group-add "$gid"); done
load() { cut -d' ' -f1 /proc/loadavg; }
low() { awk -v l="$(load)" 'BEGIN{exit !(l <= 4)}'; }
tag=""
if [ "${SPEED:-0}" = 1 ]; then
  t0=$(date +%s); until low || [ $(( $(date +%s) - t0 )) -ge 1800 ]; do sleep 30; done
  low || tag=" contended"
fi
l0=$(load)
name="r2-$NAME-$$"
$REPO/workspace/gpu-step.sh $((LIMIT + 60)) docker run --rm --name "$name" "${gpu[@]}" \
  --user "$(id -u):$(id -g)" -e HOME=/tmp "${extra[@]}" "$IMG" timeout -k 10 "$LIMIT" "$@" > "$O/$NAME.log" 2>&1
rc=$?
l1=$(load)
if [ "${SPEED:-0}" = 1 ] && ! awk -v a="$l0" -v b="$l1" 'BEGIN{exit !(a <= 4 && b <= 4)}'; then tag=" contended"; fi
docker rm -f "$name" > /dev/null 2>&1
echo $rc > "$O/$NAME.rc"
echo "$NAME rc=$rc load $l0 -> $l1$tag heavy=${GPU_HEAVY:-0} risky=${GPU_RISKY:-0} $(date +%T)" >> "$O/summary.txt"
[ $rc -ne 75 ] && [ $rc -ne 76 ] && touch "$O/$NAME.done"
exit $rc
