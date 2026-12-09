# Sourced by the B5 drivers: the baseline's models, the llama-server arguments Ollama 0.40.19 passes for their tags
# (as in B1), and bench LABEL NPRED MODEL ARGS... (one server start, one llmbench pass, stop). The fit target is
# start-ollama.sh's margin: VRAM held by non-ROCm clients (the desktop) + 512 MiB, read just before the load.
GEMMA=models/blobs/sha256-69d2613cfed771fb678b6abb6e4cb818cd374e805a9bc90b70a9619b8845c527
Q35=models/blobs/sha256-ae2fb73ac0da875640269f1e65e9c7fb415b066c6d544c3eef9adb0d03f04792
Q38=import/qwen3.8-27b/Qwen3.8-27B-UD-Q4_K_M.gguf
GEMMA_ARGS="-c 65536 -np 1 --load-mode none -ctk q8_0 -ctv q8_0 -fa auto -b 1024 -ub 1024"
Q35_ARGS="-c 32768 -np 1 --load-mode none -ctk q8_0 -ctv q8_0 -fa auto -b 2048 -ub 2048"
ollama_nonrocm() {  # MiB of VRAM held by clients other than ROCm processes (the desktop)
  local rocm=0 f
  for f in /sys/class/kfd/kfd/proc/*/vram_*; do [ -r "$f" ] && rocm=$(( rocm + $(cat "$f") )); done
  echo $(( ($(cat /sys/class/drm/card1/device/mem_info_vram_used) - rocm) / 1048576 ))
}
# FIT_EXTRA (MiB) widens the margin: on b12734 the MoE runs end 550-750 MiB above the fit's plan, which at 512 MiB
# leaves the desktop's framebuffers almost no room.
ollama_fitt() { echo $(( $(ollama_nonrocm) + 512 + ${FIT_EXTRA:-0} )); }
bench() {  # LABEL NPRED MODEL ARGS...
  local l=$1 n=$2 m=$3; shift 3
  export FITT; FITT=$(ollama_fitt)
  echo "fit target: $FITT MiB, desktop $(desktop), VRAM before load $(vram) MiB"
  "$H/srv.sh" "$l" "$m" "$@" || return 1
  vram_watch b5srv & local w=$!
  python3 "$H/llmbench.py" server x "$l" "$OUT/bench" "$n"; local rc=$?
  echo "loaded: VRAM $(vram) MiB"
  "$H/srv.sh" --stop "$l"
  wait $w
  grep -E 'model buffer size|KV buffer size|compute buffer size|offloaded|fitting params|projected' "$OUT/srv-$l.log" | tail -10
  return $rc
}
export GEMMA Q35 Q38 GEMMA_ARGS Q35_ARGS
export -f bench ollama_fitt ollama_nonrocm
