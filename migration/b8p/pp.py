#!/usr/bin/env python3
"""pp.py OUT_JSON MARKS PLAN: long prompts through llama-server's /completion on 127.0.0.1:8091 (SERVER_URL
overrides), one generated token each, no prompt cache.

PLAN is a comma list of KIND:REP (KIND p2k or p8k from b3/prompts.json, the bench's long prompts). The request text
is "Request REP of 2.\\n" + the prompt, raw (no chat template), so both stacks read the same token stream; REP 0 is the
warm-up. MARKS gets one line per request: "KIND-REP begin_ns end_ns", CLOCK_MONOTONIC of the host, which the rocprof
traces of the containers share (pseg.py --marks). PP_PAUSE seconds of idle between requests (default 0) let
pseg.py tell the requests apart by the device's idle time if the trace uses another clock. OUT_JSON gets every
request's timings."""
import json, os, sys, time, urllib.request, pathlib

out, marks, plan = sys.argv[1:4]
P = json.load(open(pathlib.Path(__file__).resolve().parent.parent / "b3" / "prompts.json"))
url = os.environ.get("SERVER_URL", "http://127.0.0.1:8091") + "/completion"
pause = float(os.environ.get("PP_PAUSE", "0"))
res = []
with open(marks, "w") as mk:
    for item in plan.split(","):
        time.sleep(pause)
        kind, rep = item.split(":")
        body = {"prompt": f"Request {rep} of 2.\n" + P[kind], "n_predict": 1, "temperature": 0, "top_k": 1,
                "seed": 1, "cache_prompt": False}
        req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        t0 = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
        r = json.load(urllib.request.urlopen(req, timeout=3600))
        t1 = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
        t = r["timings"]
        res.append({"id": f"{kind}-{rep}", "kind": kind, "rep": int(rep), "prompt_n": t["prompt_n"],
                    "prompt_ms": t["prompt_ms"], "pp": t["prompt_per_second"], "wall": (t1 - t0) / 1e9})
        mk.write(f"{kind}-{rep} {t0} {t1}\n"); mk.flush()
        print(f"{kind}-{rep}: prompt {t['prompt_n']} tok in {t['prompt_ms']:.1f} ms = {t['prompt_per_second']:.1f} tok/s "
              f"(request {(t1 - t0) / 1e9:.2f} s)", flush=True)
json.dump(res, open(out, "w"), indent=1)
for kind in ("p2k", "p8k"):
    xs = [r["pp"] for r in res if r["kind"] == kind and r["rep"] > 0]
    if xs:
        print(f"SUMMARY {kind} {sum(xs) / len(xs):.1f} tok/s over {len(xs)} request(s)")
