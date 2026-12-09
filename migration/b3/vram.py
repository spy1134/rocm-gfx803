#!/usr/bin/env python3
"""vram.py LABEL OUTFILE: the llmbench prompts (warm-up, six greedy at 64 tokens, the 2k and 8k prompts once) against
llama-server on 127.0.0.1:8091, the card's VRAM in use after each request (sysfs), one line per request."""
import json, sys, time, urllib.request, pathlib
label, outfile = sys.argv[1:3]
P = json.load(open(pathlib.Path(__file__).resolve().parent / "prompts.json"))
def vram():
    return int(open("/sys/class/drm/card1/device/mem_info_vram_used").read()) // 1048576
def ask(text, n):
    body = {"messages": [{"role": "user", "content": text}], "temperature": 0, "top_k": 1, "seed": 1, "max_tokens": n,
            "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request("http://127.0.0.1:8091/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=7200))["timings"]
out = open(outfile, "a")
def log(what, t=None):
    line = f"{time.strftime('%T')} {label} {what:10s} vram {vram()} MiB" + (f"  prompt {t['prompt_n']} gen {t['predicted_n']}" if t else "")
    print(line, flush=True); out.write(line + "\n"); out.flush()
log("loaded")
log("warmup", ask(P["warmup"], 8))
for p in P["greedy"]:
    log(p["id"], ask(p["text"], 64))
log("p2k", ask(P["p2k"], 16))
log("p8k", ask(P["p8k"], 16))
