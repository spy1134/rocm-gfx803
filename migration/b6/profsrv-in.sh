#!/bin/bash
# Runs inside the container: llama-server under rocprof's kernel trace, one greedy 128-token completion of a fixed
# prompt (ignore_eos), then a clean stop so rocprof writes its trace. Args: SERVER_BIN, then llama-server arguments.
S=$1; shift
cd /o || exit 1
/opt/rocm/bin/rocprof --stats -o /o/run.csv "$S" --host 127.0.0.1 --port 8095 "$@" > /o/server.log 2>&1 &
RP=$!
for i in $(seq 600); do
  python3 -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8095/health',timeout=2)" 2>/dev/null && break
  sleep 1
done
python3 - <<'PY'
import json, urllib.request
body = {"prompt": "Write the opening of a short story about a lighthouse keeper who finds a message in a bottle.",
        "n_predict": 128, "temperature": 0, "top_k": 1, "seed": 1, "ignore_eos": True, "cache_prompt": False}
for i in range(2):
    r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8095/completion",
        json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800))
    print("timings", json.dumps(r.get("timings")))
PY
pkill -INT -x llama-server
wait $RP
echo "rocprof exit $?"
