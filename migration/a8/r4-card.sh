#!/bin/bash
# r4-card.sh: A8's llama.cpp image on the R4 base (ROCm 10.2, toolchain with LLVM patch 0010) against the same image
# on R3, on the card. A8 left the 10.2 images short of the 6.4.4 stack mainly in the Q4_K MMQ J16 kernels: LLVM 24
# no longer forms v_mad_i32_i24 when a byte extract feeds an SDWA multiply, the kernels spill in their dot-product
# loop, and MUL_MAT q4_K at 9-33 columns runs ~9x slower (chat-length prompts read 1.2-1.9x slower). Variant d
# (that one file compiled without SDWA) proved the cause; 0010 fixes it in the compiler. This queue checks that R4's
# image has the fix in its code, is still right, and is as fast as variant d, then measures the models end to end.
#   0. Card-free: the R4 gate must have finished; builds a8-ollama:b12734-r4 (Dockerfile.a8 from A8_REV, whose patch
#      files are the ones the R3 image was built from, so only the base and the compiler differ) and, with B7=1,
#      b7-ollama:b12734-r4 (migration/b7/Dockerfile.b7r4 from B7_REV, default the branch head); then the Q4_K J16
#      kernels' code against the 6.4.4 and R3 builds (kmeta.sh + allloops.py; recorded, never stops the queue).
#   1. Correctness against the CPU: test-backend-ops every op (four groups) and the gfx803 attention cases; then the
#      risky sets (headless only: m1/gate.sh risky).
#   2. Op speed, R4 against R3 in the same session, two alternating rounds: MUL_MAT / MUL_MAT_ID of the models' weight
#      types (q4_K at 14336x4096 n = 8-33 and 512 is the pass line: near variant d), attention at head 64-512.
#   3. KL divergence against the CPU: m1/gate.sh check (Gemma 4, Qwen3.6 35B, Qwen3.5 9B, q8_0 cache in one-token
#      batches) and migration/q9/run.sh (the 9B's KL pair plus its speed set against the 6.4.4 reference).
#   4. End to end, two alternating rounds: Gemma 4 and Qwen3.6 35B under the A8 speed arguments, R4 / R3 / B7 on R4 /
#      B6 (the same patch set as A8 on the 6.4.4 base, the parity reference). The short greedy prompts (19-58 tokens)
#      are the ones the fix should speed up; the 2k / 8k reads and generation are the control.
# Card steps go through workspace/gpu-step.sh (b3/lib.sh's step / qstep: lock, hold, kernel-log check). Correctness
# steps may run beside a desktop session; speed steps wait for a one-minute load <= 4 with no desktop session. A step
# with a .done marker in OUT is skipped, so a rerun continues where the last one stopped; a hold (75) or a GPU message
# (76) stops the queue, and a 76 step is never repeated. Summary: OUT/summary.txt, last line "R4CARD DONE: n failed".
#   setsid nohup $LLAMA_TREE/migration/a8/r4-card.sh > $A8/r4-card.out 2>&1 &
# Environment: OUT (default $A8/out-r4), JOBS (image builds, default 8), A8_REV (default 3f72d0d), B7 (default 1),
# B7_REV (default the branch head), E2E_B6 (default 1), R4CARD_NO_GATE_CHECK=1 (run without a finished R4 gate).
LLW=$LLAMA_TREE
SCR=$REPO/workspace/scratch/rocm10
R4I=a8-ollama:b12734-r4 R3I=a8-ollama:b12734-r3 B7I=b7-ollama:b12734-r4 B6I=b6-ollama:b12734
export IMG=$R4I OUT=${OUT:-$SCR/a8/out-r4}
. "$LLW/migration/a8/lib.sh"
set -o pipefail
TAG=a8r4
JOBS=${JOBS:-8}
A8_REV=${A8_REV:-3f72d0d}
B7=${B7:-1}
B7_REV=${B7_REV:-$(git -C "$LLW" rev-parse --short HEAD)}
E2E_B6=${E2E_B6:-1}
OUT7=$OUT/b7r4
mkdir -p "$OUT7"
note() { echo "$(date +%T) $*" | tee -a "$SUM"; }
bad() { FAILS=$((FAILS + 1)); note "FAILED $*"; }
halt() { note "R4CARD STOPPED: $1"; exit "${2:-1}"; }
have() { docker image inspect "$1" >/dev/null 2>&1; }
# sub SUMFILE CMD...: a sub-driver (m1/gate.sh, q9/run.sh) whose last summary line counts its failed steps.
sub() {
  local sf=$1 rc n; shift
  "$@"; rc=$?
  { [ $rc = 75 ] || [ $rc = 76 ]; } && halt "rc=$rc in: $*" $rc
  n=$(tail -1 "$sf" 2>/dev/null | grep -oE '[0-9]+ step\(s\) FAILED' | cut -d' ' -f1)
  if [ -n "$n" ]; then FAILS=$((FAILS + n)); note "sub-driver done, $n failed: $*"
  else bad "sub-driver rc=$rc without its result line: $*"; fi
}
# itbo LABEL IMAGE ENV... -- ARGS...: an image's own test-backend-ops, ROCm0 against the CPU (vtbo of lib.sh for a
# whole image instead of a library variant).
itbo() {
  local l=$1 im=$2 e=() w=; shift 2
  while [ "$1" != -- ]; do e+=("$1"); shift; done; shift
  . $LLAMA_TREE/container-args.sh; gfx803_gpu_args
  echo "image $im $(imgid "$im"), env ${e[*]}, load $(cut -d' ' -f1-3 /proc/loadavg)"
  # a perf run holds the card with single dispatches of seconds; a desktop session that starts meanwhile would time
  # out its ring behind them (the 2026-12-01 reset storms), so the container is stopped the moment one appears
  if [ "${1:-}" = perf ]; then
    ( while sleep 2; do desktop_up && { docker kill b3s-tbo-$l >/dev/null 2>&1; echo "desktop session: perf run stopped"; break; }; done ) & w=$!
  fi
  docker run --rm --name b3s-tbo-$l "${GFX803_ARGS[@]}" "${e[@]}" -e LD_LIBRARY_PATH=/opt/b1/bin -w /opt/b1/bin \
    --entrypoint /opt/b1/bin/test-backend-ops "$im" "$@" > "$OUT/tbo-$l.full.log" 2>&1
  local rc=$?
  [ -n "$w" ] && { kill "$w" 2>/dev/null; wait "$w" 2>/dev/null; }
  sed 's/\x1b\[[0-9;]*m//g' "$OUT/tbo-$l.full.log" | grep -E 'tests passed|FAIL|us/run' | grep -v 'not supported' | tail -30
  [ "${1:-}" = perf ] || grep -q 'tests passed' "$OUT/tbo-$l.full.log" || return 1
  return $rc
}
export -f itbo

echo "$(date -Is) r4-card.sh: OUT $OUT, A8_REV $A8_REV, B7=$B7 B7_REV $B7_REV" >> "$SUM"

# 0. Card-free.
have rocm-gfx803:rocm10.2-r4 && have rocm-gfx803:rocm10.2-r4-toolchain || halt "the R4 base or toolchain image is missing"
GS=$SCR/r4/gate/summary.txt
if [ "${R4CARD_NO_GATE_CHECK:-0}" != 1 ]; then
  tail -1 "$GS" 2>/dev/null | grep -q 'R2 GATE DONE' || halt "the R4 gate has not finished ($(tail -1 "$GS" 2>/dev/null))"
fi
note "R4 gate: $(tail -1 "$GS" 2>/dev/null); FAILED lines in its summary: $(grep -c FAILED "$GS" 2>/dev/null)"

# build NAME TAG STAGE DOCKERFILE REV: the image and its builder stage (the builder keeps the patched tree for
# variant.sh) from a clean export of REV, so a later edit of the branch cannot change what is measured.
build() {
  local name=$1 tag=$2 stage=$3 df=$4 rev=$5 ctx=$OUT/ctx-$1 g rc t0
  if have "$tag"; then note "ok build-$name: $tag exists $(imgid "$tag")"; return 0; fi
  g=$(df -BG --output=avail $DATA | tail -1 | tr -dc 0-9)
  [ "$g" -ge 40 ] || { bad "build-$name: ${g} GB free on the array, under the 40 GB a build may take"; return 1; }
  rm -rf "${ctx:?}"; mkdir -p "$ctx"
  git -C "$LLW" archive "$rev" patches migration/m1/tbo-m1-cases.patch "$df" | tar -x -C "$ctx" \
    || { bad "build-$name: git archive $rev"; return 1; }
  local a=(--build-arg JOBS="$JOBS" --build-arg BASE_IMAGE=rocm-gfx803:rocm10.2-r4
           --build-arg BUILDER_IMAGE=rocm-gfx803:rocm10.2-r4-toolchain -f "$ctx/$df")
  t0=$(date +%s)
  { nice -n 15 docker build "${a[@]}" --target "$stage" -t "${tag/-ollama:/-ollama-builder:}" "$ctx" \
      && nice -n 15 docker build "${a[@]}" -t "$tag" "$ctx"; } > "$OUT/build-$name.log" 2>&1
  rc=$?
  if [ $rc = 0 ]; then note "ok build-$name: $tag $(imgid "$tag") from $rev, $(( $(date +%s) - t0 ))s"
  else bad "build-$name rc=$rc: $(grep -a -m1 -E 'was not applied|lacks|ERROR' "$OUT/build-$name.log" | cut -c1-200)"; return 1; fi
}
build a8r4 "$R4I" a8-builder migration/a8/Dockerfile.a8 "$A8_REV" || halt "no $R4I"
# The R3 image's builder holds the patch files it applied; the R4 builder must hold the same ones.
if [ ! -e "$OUT/patchset.done" ]; then
  for t in r3 r4; do
    rm -rf "${OUT:?}/compat-$t"; c=$(docker create a8-ollama-builder:b12734-$t) \
      && docker cp "$c:/ollama/llama/compat" "$OUT/compat-$t" >/dev/null; docker rm "$c" >/dev/null 2>&1
  done
  if diff -r "$OUT/compat-r3" "$OUT/compat-r4" > "$OUT/patchset.diff"; then note "ok patchset: R4 builder applied the R3 builder's patch files"
  else bad "patchset: R4 and R3 builders' patch files differ (patchset.diff)"; fi
  touch "$OUT/patchset.done"
fi
[ "$B7" = 1 ] && build b7r4 "$B7I" b7-builder migration/b7/Dockerfile.b7r4 "$B7_REV"
have "$B7I" || B7=0

# The Q4_K MMQ J16 kernels in the R4 image's code: 6.4.4 (B6) and R3 tables from the q4k investigation (R3 = variant
# c, the R3 image's device code).
if [ ! -e "$OUT/static.done" ]; then
  Q4O=$SCR/q4k/out ok=1 ck=r4 cols=()
  for n in r4 b7r4; do
    im=$R4I; [ $n = b7r4 ] && { [ "$B7" = 1 ] || continue; im=$B7I; ck=r4,b7r4; }
    if [ ! -s "$OUT/isa-$n/loops.tsv" ]; then
      "$D8/isa.sh" "$im" "$OUT/isa-$n" >> "$OUT/static.log" 2>&1 \
        && nice -n 15 python3 "$D8/allloops.py" "$OUT/isa-$n/disasm.txt" "$OUT/isa-$n/loops.tsv" >> "$OUT/static.log" 2>&1 \
        || ok=0
      rm -f "$OUT/isa-$n/disasm.txt" "$OUT/isa-$n/notes.txt"
    fi
    cols+=("$n=$OUT/isa-$n/loops.tsv")
  done
  if [ $ok = 1 ]; then
    python3 "$D8/r4cmp.py" static b6="$Q4O/loops-b6.tsv" r3="$Q4O/loops-c.tsv" "${cols[@]}" --check "$ck" > "$OUT/static.txt" 2>&1
    rc=$?
    if [ $rc = 0 ]; then note "ok static: $(tail -1 "$OUT/static.txt")"; else bad "static: $(tail -1 "$OUT/static.txt") (static.txt)"; fi
  else bad "static: kernel tables not built (static.log)"; fi
  touch "$OUT/static.done"
fi

# 1. Correctness.
GPU_HEAVY=0 step probe 600 bash -c '. $LLAMA_TREE/container-args.sh; gfx803_gpu_args
  docker run --rm --name b3s-probe "${GFX803_ARGS[@]}" -e LD_LIBRARY_PATH=/opt/b1/bin --entrypoint bash "$IMG" -c "
    rocminfo | grep -E \"^  Name: +gfx803|KERNEL_DISPATCH\" | head -4
    rocminfo | grep -q KERNEL_DISPATCH || exit 1
    /opt/b1/bin/llama-server --list-devices 2>&1 | tail -3
    /opt/b1/bin/llama-server --list-devices 2>&1 | grep -q ROCm0"'
for g in 1:'^[A-E]' 2:'^F' 3:'^[G-M]' 4:'^[N-Z]'; do
  GPU_HEAVY=0 step tbo-all-${g%%:*} 7200 bash -c 'tbo "$1" -- -b ROCm0 -o "$2"' _ all-${g%%:*} "${g#*:}"
done
GPU_HEAVY=0 step tbo-gcn4 7200 bash -c 'tbo gcn4 -e GGML_TBO_GCN4=eval -- -b ROCm0 -o FLASH_ATTN_EXT'
if [ "$B7" = 1 ]; then
  for g in 1:'^[A-E]' 2:'^F' 3:'^[G-M]' 4:'^[N-Z]'; do
    GPU_HEAVY=0 step tbo7-all-${g%%:*} 7200 bash -c 'itbo "$1" "$2" -- -b ROCm0 -o "$3"' _ b7all-${g%%:*} "$B7I" "${g#*:}"
  done
  GPU_HEAVY=0 step tbo7-gcn4 7200 bash -c 'itbo b7gcn4 "$1" -e GGML_TBO_GCN4=eval -- -b ROCm0 -o FLASH_ATTN_EXT' _ "$B7I"
fi
# The risky sets need a headless host: gate.sh refuses (75) with a desktop session up, which stops this queue too.
sub "$SUM" env TAG=$TAG "$D8/../m1/gate.sh" risky
[ "$B7" = 1 ] && sub "$OUT7/summary.txt" env IMG="$B7I" OUT="$OUT7" TAG=b7r4 "$D8/../m1/gate.sh" risky

# 2. Op speed, R4 and R3 alternating (the second round in the other order), one container per call.
for r in 1 2; do
  order="r4:$R4I r3:$R3I"; [ $r = 2 ] && order="r3:$R3I r4:$R4I"
  for x in $order; do n=${x%%:*} im=${x#*:}
    qstep p-mm-$n-$r 3600 bash -c 'itbo "$1" "$2" -- perf -b ROCm0 -o MUL_MAT -p "type_a=(q4_K|q5_K|q6_K|q8_0|q5_0|iq4_xs)"' _ p-mm-$n-$r "$im"
    qstep p-mmid-$n-$r 3600 bash -c 'itbo "$1" "$2" -- perf -b ROCm0 -o MUL_MAT_ID -p "type_a=(q4_K|q5_K|q6_K|q8_0|q5_0|iq4_xs)"' _ p-mmid-$n-$r "$im"
  done
done
fa="r4:$R4I r3:$R3I"; [ "$B7" = 1 ] && fa="$fa b7r4:$B7I"
for x in $fa; do n=${x%%:*} im=${x#*:}
  qstep p-fa-$n 3600 bash -c 'itbo "$1" "$2" -e GGML_TBO_GCN4=perf -- perf -b ROCm0 -o FLASH_ATTN_EXT -p "hsk=(64|128|256|512)"' _ p-fa-$n "$im"
done
python3 "$D8/r4cmp.py" q4k "$OUT" r4=p-mm-r4-1,p-mm-r4-2 r3=p-mm-r3-1,p-mm-r3-2 > "$OUT/q4k-r4-vs-r3.txt" 2>&1
if [ $? = 0 ]; then note "ok q4k-timing: $(tail -1 "$OUT/q4k-r4-vs-r3.txt")"; else bad "q4k-timing: $(tail -1 "$OUT/q4k-r4-vs-r3.txt") (q4k-r4-vs-r3.txt)"; fi
python3 "$D8/r4cmp.py" ops "$OUT" r4=p-mm-r4-1,p-mm-r4-2 r3=p-mm-r3-1,p-mm-r3-2 > "$OUT/ops-mm.txt" 2>&1
python3 "$D8/r4cmp.py" ops "$OUT" r4=p-mmid-r4-1,p-mmid-r4-2 r3=p-mmid-r3-1,p-mmid-r3-2 > "$OUT/ops-mmid.txt" 2>&1
python3 "$D8/r4cmp.py" ops "$OUT" r4=p-fa-r4 r3=p-fa-r3 $([ "$B7" = 1 ] && echo b7r4=p-fa-b7r4) > "$OUT/ops-fa.txt" 2>&1

# 3. KL divergence. gate.sh check's test-backend-ops steps are the ones of step 1 (same names, skipped).
sub "$SUM" env TAG=$TAG "$D8/../m1/gate.sh" check
sub "$SCR/q9/$TAG/summary.txt" "$LLW/migration/q9/run.sh" "$R4I" "$TAG"
if [ "$B7" = 1 ]; then
  export FIT_PLUS_DESKTOP=1
  step kld7-g-ub1 5400 env IMG="$B7I" FITT=2200 BASE=gemma-chat $K gemma-chat-gpu-ub1-b7r4 $GEMMA $T/chat-text.txt 6 gpu -b 2048 -ub 1 $L
  step kld7-g-def 3600 env IMG="$B7I" FITT=2200 BASE=gemma-chat $K gemma-chat-gpu-b7r4 $GEMMA $T/chat-text.txt 6 gpu $L
  step kld7-q-ub1 3600 env IMG="$B7I" BASE=q35-text $K q35-text-gpu-ub1-b7r4 $Q35 $T/kld-text.txt 2 gpu -b 2048 -ub 1 $L
  step kld7-q-def 3600 env IMG="$B7I" BASE=q35-text $K q35-text-gpu-b7r4 $Q35 $T/kld-text.txt 2 gpu $L
  unset FIT_PLUS_DESKTOP
fi

# 4. End to end, two rounds; the second round runs the images in the reverse order.
e2e="r4:$R4I r3:$R3I"; [ "$B7" = 1 ] && e2e="$e2e b7r4:$B7I"; [ "$E2E_B6" = 1 ] && have "$B6I" && e2e="$e2e b6:$B6I"
for r in 1 2; do
  order=$e2e; [ $r = 2 ] && order=$(echo $e2e | tr ' ' '\n' | tac | tr '\n' ' ')
  for x in $order; do n=${x%%:*} im=${x#*:}
    qstep e2e-g-$n-$r 5400 env IMG="$im" bash -c 'benchm "$@"' _ e2e-g-$n-$r 256 ollama+256 $GEMMA $GEMMA_ARGS $L
    qstep e2e-q-$n-$r 5400 env IMG="$im" bash -c 'benchm "$@"' _ e2e-q-$n-$r 256 ollama+256 $Q35 $Q35_ARGS $L
  done
done
for m in g q; do
  args=(); for x in $e2e; do n=${x%%:*}; args+=("$n=e2e-$m-$n-1,e2e-$m-$n-2"); done
  python3 "$D8/r4cmp.py" e2e "$OUT" "${args[@]}" > "$OUT/e2e-$m.txt" 2>&1
done
note "tables: static.txt q4k-r4-vs-r3.txt ops-mm.txt ops-mmid.txt ops-fa.txt e2e-g.txt e2e-q.txt; 9B: $SCR/q9/$TAG/summary.txt"
echo "R4CARD DONE: $FAILS failed $(date -Is)" | tee -a "$SUM"
