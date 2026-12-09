#!/bin/bash
# run-streamk.sh: which MMQ launches take the stream-K path on this card. MMQ has no runtime switch for stream-K
# (the per-type choice is compiled into mmq-config-gcn.cuh), so the check is whether the stream-K fixup kernel
# (mul_mat_q_stream_k_fixup) runs at all, under rocprof's kernel statistics: in the MUL_MAT and MUL_MAT_ID test
# cases (which then also say whether those results were right), and in a model's prompt batch (Qwen3.6 35B,
# llama-perplexity over one 2048-token chunk at the default batch).
. $LLAMA_B12973_TREE/migration/b9/drv/b1/lib.sh
. $LLAMA_B12973_TREE/container-args.sh; gfx803_gpu_args
export GFX803_ARGS_STR="${GFX803_ARGS[*]}"
P=$OUT/streamk; mkdir -p "$P"; chmod 777 "$P"; export P
prof() {  # LABEL BINARY ARGS...
  local l=$1; shift
  mkdir -p "$P/$l"; chmod 777 "$P/$l"
  # shellcheck disable=SC2086
  docker run --rm --name b9-b1prof $GFX803_ARGS_STR -e LD_LIBRARY_PATH=/opt/b1/bin -w /opt/b1/bin \
    -v "$P/$l:/o" -v "$R/ollama:$R/ollama:ro" -v "$R/workspace/baseline-6.4.4/llm/texts:/txt:ro" -e HOME=/o \
    --entrypoint /opt/rocm/bin/rocprof "$IMG" --stats -o /o/run.csv "$@"
  echo "== stream-K fixup kernels in $l (name, calls, ns):"
  grep 'stream_k_fixup' "$P/$l"/run.stats.csv | awk -F'",' '{print substr($1, 1, 70), $2}' | cut -d, -f1-3
}
export -f prof
step sk-tbo-mm 3600 bash -c 'prof tbo-mm /opt/b1/bin/test-backend-ops test -b ROCm0 -o MUL_MAT'
step sk-tbo-mmid 3600 bash -c 'prof tbo-mmid /opt/b1/bin/test-backend-ops test -b ROCm0 -o MUL_MAT_ID'
step sk-q35-pp 3600 bash -c 'prof q35-pp /opt/b1/bin/llama-perplexity -m $R/ollama/models/blobs/sha256-ae2fb73ac0da875640269f1e65e9c7fb415b066c6d544c3eef9adb0d03f04792 -f /txt/kld-text.txt -c 2048 --chunks 1 -t 8'
echo "STREAMK DONE $(date -Is): $FAILS step(s) FAILED" | tee -a "$SUM"
