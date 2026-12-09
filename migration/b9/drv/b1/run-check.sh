#!/bin/bash
# run-check.sh: the "check early" items of B1 that need a model.
#   1. Qwen3.6 35B at two parallel requests (-np 2, as Ollama 0.40.19 now passes with OLLAMA_NUM_PARALLEL=2).
#   2. Upstream's MoE expert cache (--moe-cache-mib): speed through llama-server and KL divergence at a one-token
#      batch, Gemma 4 and Qwen3.6 35B. llama-server's fit does not count the cache, so the fit target grows by the
#      cache size; the cache sizes are the baseline's hot-list budgets (Gemma 3,524 MiB, Qwen 4,452 MiB).
#   3. Copy of the used experts for prompt batches (llama_context::sched_copy_experts): Gemma 4 with every expert
#      in system RAM (-cmoe), default batch, KL divergence; every MoE layer of every batch then goes through it.
#   3b. The shipped GPU stack against the new Gemma reference (kld-old.sh).
#   4. Ollama 0.40.19's GPU discovery on this card (no model loaded, empty model directory).
. $LLAMA_B12973_TREE/migration/b9/drv/b1/lib.sh
. "$H/bench-lib.sh"
K=$H/kld.sh
T=$R/workspace/baseline-6.4.4/llm/texts
# shellcheck disable=SC2086
np2() {
  export FITT=$(ollama_fitt); echo "fit target: $FITT"
  "$H/srv.sh" q35-np2 $Q35 -c 65536 -np 2 --load-mode none -ctk q8_0 -ctv q8_0 -fa auto -b 2048 -ub 2048 || return 1
  python3 "$H/np2.py" q35-np2 "$OUT/bench" 256; local rc=$?
  echo "loaded: VRAM $(vram) MiB"; "$H/srv.sh" --stop q35-np2
  grep -E 'n_parallel|n_slots|KV buffer size|compute buffer size' "$OUT/srv-q35-np2.log" | tail -6
  return $rc
}
cachebench() {  # LABEL MIB SHARE MODEL NPRED ARGS...
  local l=$1 mib=$2 share=$3 m=$4 n=$5; shift 5
  bench "$l" "$n" $(( $(ollama_fitt) + mib )) "$m" "$@" --moe-cache-mib "$mib" --moe-cache-cpu-share "$share"
}
export -f np2 cachebench
step check-q35-np2 3600 bash -c np2
step check-gemma-cache-s0 3600 bash -c 'cachebench "$@"' _ gemma-cache-s0 3524 0 $GEMMA 256 $GEMMA_ARGS
step check-gemma-cache-s05 3600 bash -c 'cachebench "$@"' _ gemma-cache-s05 3524 0.5 $GEMMA 256 $GEMMA_ARGS
step check-q35-cache-s0 3600 bash -c 'cachebench "$@"' _ q35-cache-s0 4452 0 $Q35 256 $Q35_ARGS
step check-q35-cache-s05 3600 bash -c 'cachebench "$@"' _ q35-cache-s05 4452 0.5 $Q35 256 $Q35_ARGS
step kld-gemma-gpu-ub1-cache 3600 env FITT=$((2200 + 3524)) $K gemma-chat-gpu-ub1-cache $GEMMA $T/chat-text.txt 6 gpu -b 2048 -ub 1 --moe-cache-mib 3524
step kld-q35-gpu-ub1-cache 3600 env FITT=$((1400 + 4452)) $K q35-text-gpu-ub1-cache $Q35 $T/kld-text.txt 2 gpu -b 2048 -ub 1 --moe-cache-mib 4452
step kld-gemma-gpu-cmoe 3600 $K gemma-chat-gpu-cmoe $GEMMA $T/chat-text.txt 6 gpu -cmoe
# The shipped stack's GPU (b11232 + patches, the baseline's tools) against the new CPU reference: the new reference's
# token stream parses Gemma 4's turn markers as control tokens, which b11232's tokenizer never produced, so this is
# the only like-for-like GPU comparison on that stream.
step kld-gemma-oldgpu-newref 3600 env FITT=2200 IMG=rocm-gfx803-ollama:latest KBIN=$R/workspace/baseline-6.4.4/llm/kbin BASE=gemma-chat $H/kld-old.sh gemma-chat-oldgpu $GEMMA $T/chat-text.txt 6 gpu
. $LLAMA_B12973_TREE/container-args.sh; gfx803_gpu_args
export GFX803_ARGS_STR="${GFX803_ARGS[*]}"
discover() {
  local d; d=$(mktemp -d "$OUT/ollama-home.XXXX"); chmod 777 "$d"
  # shellcheck disable=SC2086
  docker run -d --init --name b9-b1ollama $GFX803_ARGS_STR -e OLLAMA_MODELS=/h/models -v "$d:/h" -e HOME=/h "$IMG" >/dev/null || return 1
  for _ in $(seq 90); do docker logs b1ollama 2>&1 | grep -q 'inference compute' && break; sleep 1; done
  docker exec b1ollama ollama --version; docker logs b1ollama 2>&1 | grep -E 'inference compute|discover|error|ERROR' | tail -8
  docker rm -f b1ollama >/dev/null
  return 0
}
export -f discover
step check-ollama-discovery 600 bash -c discover
echo "CHECK DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
