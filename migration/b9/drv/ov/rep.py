#!/usr/bin/env python3
"""rep.py URL OUTJSON ROUNDS: chat-length prompts read repeatedly through llama-server's /v1/chat/completions (no
prompt cache, 4 tokens generated), the server's own prompt_ms per request; prompts = the bench set's warm-up + greedy
prompts + the 'explain' prompt repeated 2, 3, 4, 6 and 10 times (sp2/tools/rep.py plus three sizes)."""
import json, sys, time, urllib.request
P = json.load(open("$LLAMA_B12973_TREE/migration/b9/drv/b3/prompts.json"))
url, out, rounds = sys.argv[1], sys.argv[2], int(sys.argv[3])
ex = [p for p in P["greedy"] if p["id"] == "explain"][0]["text"]
prompts = [("warmup", P["warmup"])] + [(p["id"], p["text"]) for p in P["greedy"]] + \
          [(f"ex{k}", (ex + " ") * k) for k in (2, 3, 4, 6, 10)]
def ask(t):
    body = {"messages": [{"role": "user", "content": t}], "temperature": 0, "top_k": 1, "seed": 1, "max_tokens": 4,
            "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                                                {"Content-Type": "application/json"}), timeout=600))
    tm = r["timings"]
    return {"prompt_n": tm["prompt_n"], "prompt_ms": tm["prompt_ms"], "gen_ms": tm["predicted_ms"], "wall": time.time() - t0,
            "text": r["choices"][0]["message"]["content"]}
ask(P["warmup"])
import os
if os.environ.get("ONLY"):
    # ONLY=id: just that prompt once, after the warm-up (for runs with runtime logging)
    prompts = [x for x in prompts if x[0] == os.environ["ONLY"]]
res = []
for rnd in range(rounds):
    for pid, t in prompts:
        r = ask(t); r.update(id=pid, round=rnd); res.append(r)
        print(f"r{rnd} {pid:8s} {r['prompt_n']:4d} tok prompt {r['prompt_ms']:8.1f} ms", flush=True)
        time.sleep(0.3)
json.dump(res, open(out, "w"), indent=1)
