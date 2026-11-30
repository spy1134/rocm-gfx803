#!/bin/bash
# run-bench.sh [gemma|q35|q38|all]: greedy text and speed (llmbench.py) through the B1 image's llama-server, with the
# arguments Ollama 0.40.19 passes for the baseline's tags (llm/llama_server.go: -c num_ctx, -np 1, --load-mode none
# for use_mmap false, q8_0 cache, --flash-attn auto, -b/-ub num_batch) and the fit target start-ollama.sh computes
# (VRAM in use by non-ROCm clients + 512 MiB). Qwen3.8 27B with the baseline's srv.sh arguments, plain and MTP n1.
. $LLAMA_TREE/migration/b1/lib.sh
GEMMA=models/blobs/sha256-69d2613cfed771fb678b6abb6e4cb818cd374e805a9bc90b70a9619b8845c527
Q35=models/blobs/sha256-ae2fb73ac0da875640269f1e65e9c7fb415b066c6d544c3eef9adb0d03f04792
Q38=import/qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_M.gguf
MTP=$R/ollama/import/qwen3.8-27b/mtp-Qwen3.8-27B-Q4_0.gguf
GEMMA_ARGS="-c 65536 -np 1 --load-mode none -ctk q8_0 -ctv q8_0 -fa auto -b 1024 -ub 1024"
Q35_ARGS="-c 32768 -np 1 --load-mode none -ctk q8_0 -ctv q8_0 -fa auto -b 2048 -ub 2048"
Q38_ARGS="--jinja -fa on -ctk q8_0 -ctv q8_0 -c 32768 -np 1 --load-mode none"
ollama_fitt() {  # start-ollama.sh's margin
  local rocm=0 f
  for f in /sys/class/kfd/kfd/proc/*/vram_*; do [ -r "$f" ] && rocm=$(( rocm + $(cat "$f") )); done
  echo $(( ($(cat /sys/class/drm/card1/device/mem_info_vram_used) - rocm) / 1048576 + 512 ))
}
bench() {  # LABEL NPRED FITT(ollama|none|N) MODEL ARGS...: one server start, one llmbench pass, stop
  local l=$1 n=$2 ft=$3 m=$4; shift 4
  case $ft in ollama) export FITT=$(ollama_fitt) ;; none) unset FITT ;; *) export FITT=$ft ;; esac
  echo "fit target: ${FITT:-default}"
  "$H/srv.sh" "$l" "$m" "$@" || return 1
  python3 "$H/llmbench.py" server x "$l" "$OUT/bench" "$n"; local rc=$?
  echo "loaded: VRAM $(vram) MiB"
  "$H/srv.sh" --stop "$l"
  grep -E 'MoE experts|moe_cache|model buffer size|KV buffer size|compute buffer size|offloaded|draft acceptance|fitting params|projected' "$OUT/srv-$l.log" | tail -14
  return $rc
}
export -f bench vram ollama_fitt
only=${1:-all}
# shellcheck disable=SC2086
if [ "$only" = all ] || [ "$only" = gemma ]; then
step bench-gemma-1 3600 bash -c 'bench "$@"' _ gemma-1 256 ollama $GEMMA $GEMMA_ARGS
step bench-gemma-2 3600 bash -c 'bench "$@"' _ gemma-2 256 ollama $GEMMA $GEMMA_ARGS
fi
if [ "$only" = all ] || [ "$only" = q35 ]; then
step bench-q35-1 3600 bash -c 'bench "$@"' _ q35-1 256 ollama $Q35 $Q35_ARGS
step bench-q35-2 3600 bash -c 'bench "$@"' _ q35-2 256 ollama $Q35 $Q35_ARGS
fi
if [ "$only" = all ] || [ "$only" = q38 ]; then
step bench-q38-plain 7200 bash -c 'bench "$@"' _ q38-plain 200 none $Q38 $Q38_ARGS
step bench-q38-mtp1 7200 bash -c 'bench "$@"' _ q38-mtp1 200 none $Q38 $Q38_ARGS -md $MTP --spec-type draft-mtp --spec-draft-n-max 1
fi
echo "BENCH $only DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
