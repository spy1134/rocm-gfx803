#!/bin/bash
# GPU refresh timeout patch (and 090 in Ollama's own llama-server layout), end to end through Ollama 0.40.19, B1
# image against B2: load Qwen3.5 4B with its vision projector, unload it, load it again with an image request. The
# second load needs a free-memory refresh with no runner left to ask; the log shows whether the refresh met its
# deadline, where the projector went and the fit target. Ollama 0.40 migrates its manifests on start and needs a
# writable store: a scratch store holds a copy of this tag's manifest, the blobs are mounted read-only.
. "$(dirname "$0")/lib.sh"
. $LLAMA_TREE/container-args.sh; gfx803_gpu_args
export GFX803_ARGS_STR="${GFX803_ARGS[*]}"
mkdir -p $OUT/ollama2
one() {  # label image
  local l=$1 img=$2 rc=0
  echo "vram before $(vram) MiB, load $(cut -d' ' -f1-3 /proc/loadavg)"
  # shellcheck disable=SC2086
  docker run -d --init --name b2s-ollama $GFX803_ARGS_STR -e HOME=/tmp -e OLLAMA_MODELS=/models -e OLLAMA_DEBUG=1 \
    -e LLAMA_ARG_FIT_TARGET=$(( $(vram) + 512 )) -v $B/ostore:/models -v $R/ollama/models/blobs:/models/blobs:ro -p 127.0.0.1:11435:11434 "$img" >/dev/null
  for _ in $(seq 120); do curl -sf http://127.0.0.1:11435/api/version >/dev/null && break; sleep 1; done
  local T=qwen3.5-4b-heretic:vision-64k
  curl -s http://127.0.0.1:11435/api/generate -d "{\"model\":\"$T\",\"prompt\":\"Say hi.\",\"stream\":false,\"think\":false,\"options\":{\"num_predict\":8}}" | head -c 300; echo
  curl -s http://127.0.0.1:11435/api/generate -d "{\"model\":\"$T\",\"keep_alive\":0}" >/dev/null; sleep 8
  echo "vram after unload $(vram) MiB"
  python3 - "$B/img/shapes-1080p.png" "$T" <<'PY' || rc=1
import base64, json, sys, urllib.request
img, tag = sys.argv[1:3]
b = {"model": tag, "stream": False, "think": False, "options": {"num_predict": 48, "temperature": 0},
     "messages": [{"role": "user", "content": "List the coloured shapes in this image.", "images": [base64.b64encode(open(img, "rb").read()).decode()]}]}
r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:11435/api/chat", json.dumps(b).encode()), timeout=900))
print("answer:", r["message"]["content"][:200].replace("\n", " "), "| prompt", r.get("prompt_eval_count"), "tok in", r.get("prompt_eval_duration", 0) / 1e9, "s")
PY
  docker logs b2s-ollama > $OUT/ollama2/$l.log 2>&1
  docker rm -f b2s-ollama >/dev/null
  echo "$l: $(grep -cE 'unable to refresh free memory' $OUT/ollama2/$l.log) refresh misses; $(grep -cE 'disabling multimodal projector offload' $OUT/ollama2/$l.log) projector-on-CPU decisions"
  echo "load after $(cut -d' ' -f1-3 /proc/loadavg)"
  return $rc
}
export -f one vram
step ollama2-b1 1800 bash -c 'one b1 b1-ollama:b12734'
step ollama2-b2 1800 bash -c 'one b2 b2-ollama:b12734'
