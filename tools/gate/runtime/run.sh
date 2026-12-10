#!/bin/bash
# Builds the runtime probes and runs one of them on the card in a fresh container, then checks the
# kernel log for amdgpu and KFD messages.
#
#   run.sh build IMAGE OUT                         compile every probe into OUT/bin (no card)
#   run.sh step IMAGE OUT NAME LIMIT [docker args] -- CMD [ARGS]
#
# A step holds the lock file in GPU_LOCK (default: none) from before its container starts until
# its kernel-log check is done, so it never shares the card with another job that takes the same
# lock and messages of such a job cannot land in its window. OUT/NAME.log holds the output,
# OUT/summary.txt one line per step with the exit code. The exit code is the probe's; 3 means
# the kernel log has GPU messages with fault keywords (stop and read NAME.kernel.txt).
# Docker arguments go before "--", e.g. -e CLR_GFX8_TC_INVALIDATE=0 or --pid=host.
set -euo pipefail

usage() { echo "usage: run.sh build IMAGE OUT | run.sh step IMAGE OUT NAME LIMIT [docker args] -- CMD" >&2; exit 2; }
MODE=${1:-}; IMAGE=${2:-}; OUT=${3:-}
[ -n "$MODE" ] && [ -n "$IMAGE" ] && [ -n "$OUT" ] || usage
HERE="$(cd "$(dirname "$0")" && pwd)"
TC="$(cd "$HERE/../../tc-staleness" && pwd)"
mkdir -p "$OUT/bin"
OUT="$(cd "$OUT" && pwd)"
SUMMARY="$OUT/summary.txt"
note() { echo "$*" | tee -a "$SUMMARY"; }
user_args=(--user "$(id -u):$(id -g)" -e HOME=/tmp)
mounts=(-v "$HERE:/a2:ro" -v "$TC:/tc:ro" -v "$OUT:/out")

if [ "$MODE" = build ]; then
    note "image $(docker image inspect --format '{{.Id}}' "$IMAGE") ($IMAGE), build $(date '+%F %T')"
    docker run --rm "${user_args[@]}" "${mounts[@]}" "$IMAGE" sh -c '
        set -e
        for f in /a2/*.hip; do
            n=$(basename "$f" .hip)
            hipcc --offload-arch=gfx803 -O2 "$f" -o "/out/bin/$n" -ldl -lhiprtc
        done
        hipcc --offload-arch=gfx803 -O2 /tc/loadpaths.hip -o /out/bin/loadpaths' > "$OUT/build.log" 2>&1 \
        || { note "FAIL build, see build.log"; exit 1; }
    note "built: $(ls "$OUT/bin" | tr '\n' ' ')"
    exit 0
fi

[ "$MODE" = step ] || usage
NAME=${4:?}; LIMIT=${5:?}; shift 5
extra=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do extra+=("$1"); shift; done
[ "${1:-}" = "--" ] || usage
shift

gpu_args=(--device=/dev/kfd --device=/dev/dri --group-add video)
for gid in $(stat -c %g /dev/kfd /dev/dri/renderD* | sort -u); do gpu_args+=(--group-add "$gid"); done

if [ -n "${GPU_LOCK:-}" ]; then
    exec 9>>"$GPU_LOCK"
    flock 9
fi
since=$(date '+%Y-%m-%d %H:%M:%S')
sleep 1
t0=$(date +%s.%N)
rc=0
# The timeout runs inside the container: killing the docker client would leave the container
# running. The outer one only catches a container that does not stop.
timeout "$((LIMIT + 60))" docker run --rm --name "a2-$NAME" "${gpu_args[@]}" "${user_args[@]}" "${mounts[@]}" \
    "${extra[@]}" "$IMAGE" timeout -k 10 "$LIMIT" "$@" > "$OUT/$NAME.log" 2>&1 || rc=$?
t1=$(date +%s.%N)
if docker ps -q --filter "name=^a2-$NAME\$" | grep -q .; then
    docker kill "a2-$NAME" > /dev/null
    note "STOP $NAME: container still running after the timeout, killed"
    rc=124
fi
sleep 2
lines=$(journalctl -k --since "$since" --no-pager 2>/dev/null | grep -i -E 'amdgpu|kfd|drm' || true)
krc=0
if [ -n "$lines" ]; then
    echo "$lines" > "$OUT/$NAME.kernel.txt"
    # A wave that raises an interrupt with s_sendmsg (ockl does, after every signal update of a
    # hostcall such as printf) is logged by amdgpu's gfx8 SQ handler as "SQ instruction intr
    # detected ... No EDC error has occurred"; that is not a fault.
    # A here-string, not a pipe: grep -q stops at the first match, and under pipefail the
    # writer's SIGPIPE would turn that match into "no match".
    other=$(grep -v 'SQ instruction intr detected' <<< "$lines" || true)
    if grep -i -q -E 'fault|error|reset|evict|hang|timeout|fail|ring .* (stall|timeout)|page' <<< "$other"; then
        krc=3
    fi
fi
if [ -n "${GPU_LOCK:-}" ]; then
    flock -u 9
    exec 9>&-
fi
secs=$(awk "BEGIN{printf \"%.1f\", $t1-$t0}")
if [ "$krc" -ne 0 ]; then
    note "KERNEL $NAME rc=$rc ($secs s): kernel log has GPU messages, see $NAME.kernel.txt"
    exit 3
fi
note "$NAME rc=$rc ($secs s)$([ -n "$lines" ] && echo ', amdgpu lines without fault keywords in kernel.txt')"
exit "$rc"
