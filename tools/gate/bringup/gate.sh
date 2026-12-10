#!/bin/bash
# Runs the bring-up checks on the card, each in a fresh container, and checks the
# kernel log after each one. Stops at the first failure or kernel message.
#
#   gate.sh IMAGE OUT [ROUNDS]
#
# OUT receives one log per step, the compiled test programs and summary.txt.
# Every GPU step holds the lock file in GPU_LOCK (default: none) from before
# the container starts until its kernel-log check is done, so that it never
# shares the card with another job that takes the same lock, and kernel
# messages from such a job cannot land in this step's window.
set -euo pipefail

IMAGE=${1:?usage: gate.sh IMAGE OUT [ROUNDS]}
OUT=${2:?usage: gate.sh IMAGE OUT [ROUNDS]}
ROUNDS=${3:-2}
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$OUT/bin"
OUT="$(cd "$OUT" && pwd)"
SUMMARY="$OUT/summary.txt"

gpu_args=(--device=/dev/kfd --device=/dev/dri --group-add video
          --user "$(id -u):$(id -g)")
for gid in $(stat -c %g /dev/kfd /dev/dri/renderD* | sort -u); do gpu_args+=(--group-add "$gid"); done
mounts=(-v "$HERE:/spike:ro" -v "$OUT:/out")

note() { echo "$*" | tee -a "$SUMMARY"; }

# Messages from amdgpu or KFD that mean the step is not clean.
kernel_check() {
    local since=$1 step=$2 lines
    lines=$(journalctl -k --since "$since" --no-pager 2>/dev/null \
        | grep -i -E 'amdgpu|kfd|drm' || true)
    if [ -n "$lines" ]; then
        echo "$lines" > "$OUT/$step.kernel.txt"
        # A here-string, not a pipe: grep -q stops reading at the first match, and under
        # pipefail the writer's SIGPIPE would turn that match into "no match".
        if grep -i -q -E 'fault|error|reset|evict|hang|timeout|fail|ring .* (stall|timeout)|GPU (hang|reset)|page' <<< "$lines"; then
            note "STOP $step: kernel log has GPU messages, see $step.kernel.txt"
            exit 3
        fi
        note "     $step: kernel log has amdgpu lines without fault keywords, see $step.kernel.txt"
    fi
}

step() {
    local name=$1 limit=$2; shift 2
    local since rc=0 t0 t1
    if [ -n "${GPU_LOCK:-}" ]; then
        exec 9>>"$GPU_LOCK"
        flock 9
    fi
    since=$(date '+%Y-%m-%d %H:%M:%S')
    sleep 1
    t0=$(date +%s.%N)
    # The timeout runs inside the container: killing the docker client would leave the
    # container running. The outer one only catches a container that does not stop.
    timeout "$((limit + 60))" docker run --rm --name "a1-$name" "${gpu_args[@]}" "${mounts[@]}" \
        -e HOME=/tmp -e LOG_DIR="/out/$name" "$IMAGE" timeout -k 10 "$limit" "$@" \
        > "$OUT/$name.log" 2>&1 || rc=$?
    t1=$(date +%s.%N)
    if docker ps -q --filter "name=^a1-$name\$" | grep -q .; then
        docker kill "a1-$name" > /dev/null
        note "STOP $name: container still running after the timeout, killed"
        exit 3
    fi
    sleep 2
    kernel_check "$since" "$name"
    if [ -n "${GPU_LOCK:-}" ]; then
        flock -u 9
        exec 9>&-
    fi
    if [ "$rc" -ne 0 ]; then
        note "FAIL $name rc=$rc ($(awk "BEGIN{printf \"%.1f\", $t1-$t0}") s), see $name.log"
        tail -5 "$OUT/$name.log" | tee -a "$SUMMARY"
        exit 1
    fi
    note "PASS $name ($(awk "BEGIN{printf \"%.1f\", $t1-$t0}") s): $(grep -E '^PASS' "$OUT/$name.log" | tail -1)"
}

note "image $(docker image inspect --format '{{.Id}}' "$IMAGE") ($IMAGE), $(date '+%F %T')"
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp "${mounts[@]}" "$IMAGE" sh /spike/spike.sh build /out/bin \
    > "$OUT/build.log" 2>&1 || { note "FAIL build, see build.log"; exit 1; }
note "built test programs in a container without the card"

for r in $(seq 1 "$ROUNDS"); do
    for d in rocminfo hsavadd1 hsavadd100 hsavadd10000 probe vadd1 vadd100 vadd10000 notex; do
        mkdir -p "$OUT/r$r-$d"
    done
    step "r$r-rocminfo"     60  sh /spike/spike.sh rocminfo
    step "r$r-hsavadd1"     120 sh /spike/spike.sh hsavadd /out/bin 1
    step "r$r-hsavadd100"   120 sh /spike/spike.sh hsavadd /out/bin 100
    step "r$r-hsavadd10000" 600 sh /spike/spike.sh hsavadd /out/bin 10000
    step "r$r-probe"        180 sh /spike/spike.sh probe /out/bin
    step "r$r-vadd1"        120 sh /spike/spike.sh vadd /out/bin 1
    step "r$r-vadd100"      120 sh /spike/spike.sh vadd /out/bin 100
    step "r$r-vadd10000"    600 sh /spike/spike.sh vadd /out/bin 10000
    step "r$r-notex"        120 sh /spike/spike.sh notex /out/bin
done
note "GATE PASS: $ROUNDS rounds, every step from a fresh container"
