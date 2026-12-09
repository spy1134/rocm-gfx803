# q4ask.py OUTPREFIX PORT SETS: timing probes against a llama-server, greedy, thinking off, benign prompts only.
#   gen   one ~300-token explanation (generation speed)
#   pp    a ~2.6k-token document to summarize (prompt read speed)
#   pp1   the same document with one token out (prompt phase only, for traces)
#   pause five seconds idle (separates phases in a trace)
#   chat  short chat turns (20-150 prompt tokens, 64 tokens out), each sent twice; the second send is the timed one
import json, sys, urllib.request, hashlib, time
out, port, sets = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
doc = open("$REPO/workspace/scratch/k-1123/chat-text.txt").read()[9000:18500]
CHAT = ["What is the capital of Australia?",
        "Write a Python function that returns the n-th Fibonacci number iteratively.",
        "Explain in two sentences why a truss bridge uses triangles.",
        "Rewrite this sentence to be more formal: the meeting got moved to friday cause the room was booked.",
        "Give three tips for keeping basil alive on a windowsill, one line each, and say which matters most and why. "
        "Assume a north-facing window in a cool climate and a plant bought from a supermarket.",
        "Here is a list of chores: laundry, dishes, vacuuming, watering plants, taking out the recycling, cleaning the "
        "bathroom mirror, wiping the kitchen counters, changing bed sheets. Sort them into daily, weekly and monthly, "
        "and explain the reasoning for the two least obvious ones in one sentence each."]
def ask(p, n):
    body = {"messages": [{"role": "user", "content": p}], "max_tokens": n, "temperature": 0,
            "reasoning_effort": "off", "seed": 1, "cache_prompt": False}
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                               {"Content-Type": "application/json"})
    t0 = time.time(); d = json.load(urllib.request.urlopen(r, timeout=3000)); d["wall"] = time.time() - t0
    return d
res = {}
for s in sets:
    if s == "pause":
        time.sleep(5); continue
    if s in ("gen", "pp", "pp1"):
        p, n = (("Write a detailed explanation, about 400 words, of how a refrigerator moves heat from inside to "
                 "outside.", 300) if s == "gen" else
                ("Here is a document:\n\n" + doc + "\n\nSummarize the document in three sentences.",
                 120 if s == "pp" else 1))
        d = ask(p, n); t = d["timings"]; txt = d["choices"][0]["message"].get("content") or ""
        res[s] = d
        print(f"{s}: prompt {t['prompt_n']} tok {t['prompt_per_second']:.1f}/s | gen {t['predicted_n']} tok "
              f"{t['predicted_per_second']:.2f}/s | draft {t.get('draft_n', 0)}/{t.get('draft_n_accepted', 0)} | "
              f"sha {hashlib.sha1(txt.encode()).hexdigest()[:8]} | {txt[:60]!r}", flush=True)
    elif s == "chat":
        res["chat"] = []
        for p in CHAT:
            ask(p, 64); d = ask(p, 64); t = d["timings"]
            res["chat"].append(d)
            print(f"chat: prompt {t['prompt_n']} tok {t['prompt_ms']:.0f} ms ({t['prompt_per_second']:.1f}/s) | gen "
                  f"{t['predicted_per_second']:.2f}/s", flush=True)
json.dump(res, open(out + ".json", "w"))
