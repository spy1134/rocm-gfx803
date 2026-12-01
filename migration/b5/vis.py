#!/usr/bin/env python3
"""vis.py IMAGE LABEL OUTDIR [N]: send one image N times (default 2) to llama-server on 127.0.0.1:8095 with a short
greedy question; prints prompt tokens, prompt time and the answer of each request, writes OUTDIR/LABEL.json."""
import base64, json, sys, time, urllib.request, pathlib
img, label, outdir = sys.argv[1:4]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 2
url = "data:image/png;base64," + base64.b64encode(open(img, "rb").read()).decode()
res = []
for i in range(n):
    body = {"messages": [{"role": "user", "content": [
        {"type": "text", "text": f"Request {i + 1}. Describe this picture in two sentences."},
        {"type": "image_url", "image_url": {"url": url}}]}],
        "temperature": 0, "top_k": 1, "seed": 1, "max_tokens": 80, "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False}}
    t0 = time.time()
    req = urllib.request.Request("http://127.0.0.1:8095/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=3600))
    t = r["timings"]
    res.append({"prompt_n": t["prompt_n"], "prompt_ms": t["prompt_ms"], "tg": t["predicted_per_second"],
                "wall": time.time() - t0, "text": r["choices"][0]["message"]["content"]})
    print(f"{label} image {i + 1}: prompt {t['prompt_n']} tok in {t['prompt_ms'] / 1000:.2f} s, gen {t['predicted_per_second']:.1f} tok/s,"
          f" wall {time.time() - t0:.1f} s :: {res[-1]['text'][:160]!r}", flush=True)
pathlib.Path(outdir).mkdir(parents=True, exist_ok=True)
json.dump(res, open(pathlib.Path(outdir) / f"{label}.json", "w"), indent=1)
