#!/usr/bin/env python3
"""llmbench.py ollama|server MODEL LABEL OUTDIR [NPRED]: greedy text of a fixed prompt set and prompt/generation speed.

ollama: MODEL is an Ollama tag, requests go to /api/chat on 127.0.0.1:11434 with thinking off.
server: MODEL is ignored, requests go to llama-server's /v1/chat/completions on 127.0.0.1:8091 (SERVER_URL overrides)
with thinking off.

Prompt set (prompts.json next to this script): the "greedy" prompts give the texts that later builds compare
(temperature 0, top_k 1, seed 1, NPRED tokens, default 256); "p2k" and "p8k" are two long prompts of about 2,000 and
8,000 tokens, each run twice with a different first line so that no request reuses the cached prefix of another.
LB_SET=long skips the warm-up's successors in the greedy set and runs p2k once and p8k twice (speed only).
Writes OUTDIR/LABEL.json (every response, its text and timings) and prints one line per request plus a summary.
"""
import json, os, sys, time, urllib.request, pathlib

backend, model, label, outdir = sys.argv[1:5]
npred = int(sys.argv[5]) if len(sys.argv) > 5 else 256
here = pathlib.Path(__file__).resolve().parent
P = json.load(open(here / "prompts.json"))


def post(url, body, timeout=7200):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def ask(text, n):
    t0 = time.time()
    if backend == "ollama":
        r = post("http://127.0.0.1:11434/api/chat", {
            "model": model, "messages": [{"role": "user", "content": text}], "stream": False, "think": False,
            "options": {"temperature": 0, "top_k": 1, "seed": 1, "num_predict": n}})
        pn, pd = r.get("prompt_eval_count", 0), r.get("prompt_eval_duration", 1) / 1e9
        gn, gd = r.get("eval_count", 0), r.get("eval_duration", 1) / 1e9
        out = r["message"]["content"]
        return {"prompt_n": pn, "pp": pn / pd if pd else 0, "gen_n": gn, "tg": gn / gd if gd else 0,
                "text": out, "wall": time.time() - t0, "done_reason": r.get("done_reason")}
    r = post(os.environ.get("SERVER_URL", "http://127.0.0.1:8095") + "/v1/chat/completions", {
        "messages": [{"role": "user", "content": text}], "temperature": 0, "top_k": 1, "seed": 1, "max_tokens": n,
        "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}})
    t = r["timings"]
    return {"prompt_n": t["prompt_n"], "pp": t["prompt_per_second"], "gen_n": t["predicted_n"],
            "tg": t["predicted_per_second"], "text": r["choices"][0]["message"]["content"], "wall": time.time() - t0,
            "draft_n": t.get("draft_n"), "draft_n_accepted": t.get("draft_n_accepted"),
            "done_reason": r["choices"][0].get("finish_reason")}


res = []
def run(kind, pid, text, n):
    r = ask(text, n); r.update(kind=kind, id=pid); res.append(r)
    print(f"{label} {kind:6s} {pid:12s} prompt {r['prompt_n']:5d} @ {r['pp']:7.1f}  gen {r['gen_n']:4d} @ {r['tg']:6.2f} tok/s"
          f"  ({r['wall']:.0f} s)", flush=True)

long_only = os.environ.get("LB_SET") == "long"
run("warmup", "warmup", P["warmup"], 32)
if not long_only:
    for p in P["greedy"]:
        run("greedy", p["id"], p["text"], npred)
for kind in ("p2k", "p8k"):
    for rep in ((1,) if long_only and kind == "p2k" else (1, 2)):
        run(kind, f"{kind}-{rep}", f"Request {rep} of 2.\n" + P[kind], 128)

d = pathlib.Path(outdir); d.mkdir(parents=True, exist_ok=True)
json.dump({"backend": backend, "model": model, "label": label, "npred": npred, "results": res},
          open(d / f"{label}.json", "w"), indent=1)
g = [r for r in res if r["kind"] == "greedy"]
def mean(xs): return sum(xs) / len(xs) if xs else float("nan")
print(f"{label} SUMMARY gen (greedy set) {mean([r['tg'] for r in g]):.2f} tok/s | "
      f"p2k prompt {mean([r['pp'] for r in res if r['kind'] == 'p2k']):.1f} tok/s ({[r for r in res if r['kind'] == 'p2k'][0]['prompt_n']} tok), gen {mean([r['tg'] for r in res if r['kind'] == 'p2k']):.2f} | "
      f"p8k prompt {mean([r['pp'] for r in res if r['kind'] == 'p8k']):.1f} tok/s ({res[-1]['prompt_n']} tok), gen {mean([r['tg'] for r in res if r['kind'] == 'p8k']):.2f}")
dn = sum(r.get("draft_n") or 0 for r in res); da = sum(r.get("draft_n_accepted") or 0 for r in res)
if dn:
    print(f"{label} drafted {dn}, accepted {da} ({100 * da / dn:.0f}%)")
