#!/bin/bash
# run.sh IMG TAG [OUT]: the dense gate model's set (Qwen3.5 9B Heretic Q4_K_M, whole on the card, its MTP head in the
# model file) on one of our b12734 llama.cpp images, with the image's own binaries (/opt/b1/bin), under the same
# arguments as the 6.4.4 reference (phase0/llm9b.sh on the rocm10.2 branch; figures in
# workspace/baseline-6.4.4/llm/summary.txt, steps kld-q9-* and bench-q9-*):
#   1. KL divergence against CPU logits on plain text (kld-text.txt, 2 x 2048 tokens), default batch and -ub 2 (the
#      MTP verify batch): against the b12734 CPU logits (QREF, default B1's reference directory; written by the first
#      run that finds them missing) and against the b11232 CPU logits the 6.4.4 figures were measured against.
#   2. llmbench through the image's llama-server at its default fit target: plain twice, then the MTP head drafting
#      one token; the greedy texts compared with the 6.4.4 reference's afterwards (OUT/textcmp.txt, no card).
# Every card step goes through workspace/gpu-step.sh (b3/lib.sh's step: lock, hold, kernel-log check), one container
# per call; a step with a .done marker in OUT is skipped, so a rerun continues where the last one stopped. A hold
# (75) or a GPU message (76) stops the run.
# Speed steps wait up to LOADWAIT seconds (default 7200) for a one-minute load of at most 4 with no desktop session,
# then run anyway: a run that started or ended above load 4 has CONTENDED at the end of its summary line. A desktop
# session that appears during a speed step ends the server; the step is discarded and the run stops (75).
#   setsid nohup migration/q9/run.sh b6-ollama:b12734 b6 > $R/workspace/scratch/rocm10/q9/b6.out 2>&1 &
IMG=${1:?usage: run.sh IMG TAG [OUT]} TAG=${2:?usage: run.sh IMG TAG [OUT]}
OUT=$(realpath -m "${3:-$REPO/workspace/scratch/rocm10/q9/$TAG}")
export IMG TAG OUT
. $LLAMA_B12973_TREE/migration/b9/drv/m1/lib.sh
SUM=$OUT/summary.txt
QREF=${QREF:-$NEWREF}
REFOUT=$R/workspace/baseline-6.4.4/llm
LOADWAIT=${LOADWAIT:-7200}
docker image inspect "$IMG" >/dev/null 2>&1 || { echo "no image $IMG" >&2; exit 1; }
[ -s "$R/ollama/$Q9" ] || { echo "no model $R/ollama/$Q9" >&2; exit 1; }
[ -s "$OLDREF/q9-text.bin" ] || { echo "no 6.4.4 CPU reference $OLDREF/q9-text.bin" >&2; exit 1; }
echo "$(date -Is) q9/run.sh: image $IMG $(imgid "$IMG"), tag $TAG, CPU reference $QREF" >> "$SUM"

# 1. KL divergence. Correctness only: it may run under host load, and beside a desktop session with the desktop's
#    VRAM added to the fit target.
export FIT_PLUS_DESKTOP=1
[ -s "$QREF/q9-text.bin" ] || step kld-q9-base 3600 env REF="$QREF" $K q9-text $Q9 $T/kld-text.txt 2 base
step kld-q9-gpu         3600 env REF="$QREF" BASE=q9-text $K q9-text-gpu-$TAG $Q9 $T/kld-text.txt 2 gpu
step kld-q9-gpu-ub2     3600 env REF="$QREF" BASE=q9-text $K q9-text-gpu-ub2-$TAG $Q9 $T/kld-text.txt 2 gpu -ub 2
step kld-q9-gpu-old     3600 env REF="$OLDREF" BASE=q9-text $K q9-text-gpu-old-$TAG $Q9 $T/kld-text.txt 2 gpu
step kld-q9-gpu-ub2-old 3600 env REF="$OLDREF" BASE=q9-text $K q9-text-gpu-ub2-old-$TAG $Q9 $T/kld-text.txt 2 gpu -ub 2
unset FIT_PLUS_DESKTOP

# 2. Speed. sstep NAME SECS CMD...: waits for a quiet, headless host (up to LOADWAIT), runs CMD through step with a
#    watcher that stops the server if a desktop session appears, and marks a contended run in the summary.
W=
trap '[ -n "$W" ] && kill "$W" 2>/dev/null' EXIT
sstep() {
  local name=$1 t=0
  [ -e "$OUT/$name.done" ] && return 0
  until awk '{exit !($1 <= 4)}' /proc/loadavg && ! desktop_up; do
    [ $t -ge "$LOADWAIT" ] && { echo "$(date +%T) $name: waited ${LOADWAIT}s for a quiet headless host (load $(cut -d' ' -f1-3 /proc/loadavg)), running anyway" >> "$SUM"; break; }
    sleep 60; t=$((t + 60))
  done
  rm -f "$OUT/$name.desktop"
  ( while sleep 2; do
      if desktop_up; then docker kill b9-srv >/dev/null 2>&1; date +%T > "$OUT/$name.desktop"; break; fi
    done ) & W=$!
  BENCH_ALLOW_CONTENDED=1 step "$@"
  kill "$W" 2>/dev/null; wait "$W" 2>/dev/null; W=
  if [ -e "$OUT/$name.desktop" ]; then
    echo "$(date +%T) DISCARDED $name: a desktop session appeared at $(cat "$OUT/$name.desktop"), server killed; run stopped" >> "$SUM"
    mv "$OUT/$name.log" "$OUT/$name.desktop.log"; rm -f "${OUT:?}/${name:?}.done" "$OUT/$name.desktop"
    exit 75
  fi
  if grep -aq 'CONTENDED' "$OUT/$name.log" && tail -1 "$SUM" | grep -q " $name rc="; then sed -i '$ s/$/ CONTENDED/' "$SUM"; fi
  grep -ahE ' SUMMARY | drafted ' "$OUT/$name.log" | sed 's/^/    /' >> "$SUM"
}
sstep bench-q9-plain-1 3600 bash -c 'benchm "$@"' _ q9-plain-1 200 none $Q9 $Q9_ARGS
sstep bench-q9-plain-2 3600 bash -c 'benchm "$@"' _ q9-plain-2 200 none $Q9 $Q9_ARGS
sstep bench-q9-mtp1    3600 bash -c 'benchm "$@"' _ q9-mtp1 200 none $Q9 $Q9_ARGS $Q9_MTP

# Greedy texts against the 6.4.4 reference's (same prompts, same token budget).
: > "$OUT/textcmp.txt"
for l in q9-plain-1 q9-plain-2 q9-mtp1; do
  [ -s "$OUT/bench/$l.json" ] && [ -s "$REFOUT/bench/$l.json" ] || continue
  python3 "$H/textcmp.py" "$REFOUT/bench/$l.json" "$OUT/bench/$l.json" > "$OUT/textcmp-$l.txt"
  { echo "$l against 6.4.4:"; cat "$OUT/textcmp-$l.txt"; } >> "$OUT/textcmp.txt"
  echo "    greedy texts $l against 6.4.4:$(tail -1 "$OUT/textcmp-$l.txt")" >> "$SUM"
done
echo "$(date -Is) Q9 DONE $TAG: $FAILS step(s) FAILED" | tee -a "$SUM"
