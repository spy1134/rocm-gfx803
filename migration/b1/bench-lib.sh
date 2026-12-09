# Sourced by run-bench.sh and run-check.sh: the baseline's models, the llama-server arguments Ollama 0.40.19 passes
# for their tags, and bench LABEL NPRED FITT MODEL ARGS... (one server start, one llmbench pass, stop).
GEMMA=models/blobs/sha256-69d2613cfed771fb678b6abb6e4cb818cd374e805a9bc90b70a9619b8845c527
Q35=models/blobs/sha256-ae2fb73ac0da875640269f1e65e9c7fb415b066c6d544c3eef9adb0d03f04792
Q38=import/qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_M.gguf
MTP=$R/ollama/import/qwen3.8-27b/mtp-Qwen3.8-27B-Q4_0.gguf
GEMMA_ARGS="-c 65536 -np 1 --load-mode none -ctk q8_0 -ctv q8_0 -fa auto -b 1024 -ub 1024"
Q35_ARGS="-c 32768 -np 1 --load-mode none -ctk q8_0 -ctv q8_0 -fa auto -b 2048 -ub 2048"
Q38_ARGS="--jinja -fa on -ctk q8_0 -ctv q8_0 -c 32768 -np 1 --load-mode none"
# Qwen3.5 9B (the dense gate model) carries its MTP head in the model file, so its drafter needs no -md.
Q9=import/qwen3.5-9b-heretic-ara/Qwen3.5-9B-Heretic-Q4_K_M.gguf
Q9_ARGS="--jinja -fa on -ctk q8_0 -ctv q8_0 -c 32768 -np 1 --load-mode none"
Q9_MTP="--spec-type draft-mtp --spec-draft-n-max 1"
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
export GEMMA Q35 Q38 MTP Q9 GEMMA_ARGS Q35_ARGS Q38_ARGS Q9_ARGS Q9_MTP
export -f bench vram ollama_fitt
