#!/usr/bin/env python3
"""np2.py LABEL OUTDIR [NPRED]: two requests at once against a llama-server started with -np 2 on 127.0.0.1:8091.

The six greedy prompts of prompts.json run as three pairs, both requests of a pair in flight together (thinking off,
temperature 0, top_k 1, seed 1), then once more one at a time on the same server. Writes OUTDIR/LABEL.json and prints
per request the speed and whether the concurrent text equals the one-at-a-time text.
"""
import json, sys, time, urllib.request, pathlib, threading

label, outdir = sys.argv[1:3]
npred = int(sys.argv[3]) if len(sys.argv) > 3 else 256
P = json.load(open(pathlib.Path(__file__).resolve().parent / "prompts.json"))


def ask(text):
    body = {"messages": [{"role": "user", "content": text}], "temperature": 0, "top_k": 1, "seed": 1,
            "max_tokens": npred, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request("http://127.0.0.1:8091/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=3600))
    t = r["timings"]
    return {"text": r["choices"][0]["message"]["content"], "gen_n": t["predicted_n"], "tg": t["predicted_per_second"],
            "wall": time.time() - t0}


g = P["greedy"]
conc = {}
for i in range(0, len(g), 2):
    pair = g[i:i + 2]
    th = []
    for p in pair:
        def w(p=p): conc[p["id"]] = ask(p["text"])
        th.append(threading.Thread(target=w)); th[-1].start()
    for t in th:
        t.join()
seq = {p["id"]: ask(p["text"]) for p in g}
same = 0
for p in g:
    c, s = conc[p["id"]], seq[p["id"]]
    eq = c["text"] == s["text"]
    same += eq
    print(f"{label} {p['id']:8s} concurrent {c['gen_n']:4d} tok @ {c['tg']:6.2f} tok/s | alone {s['gen_n']:4d} @ {s['tg']:6.2f}"
          f" | text {'identical' if eq else 'DIFFERS'}", flush=True)
d = pathlib.Path(outdir); d.mkdir(parents=True, exist_ok=True)
json.dump({"label": label, "concurrent": conc, "alone": seq}, open(d / f"{label}.json", "w"), indent=1)
print(f"{label} SUMMARY {same} of {len(g)} concurrent texts identical to the one-at-a-time texts")
