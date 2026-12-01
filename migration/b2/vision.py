#!/usr/bin/env python3
"""vision.py PORT IMAGE OUT.json: one greedy chat request with an image to llama-server; writes the response."""
import base64, json, sys, urllib.request
port, img, out = sys.argv[1:4]
b64 = base64.b64encode(open(img, "rb").read()).decode()
body = {"messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
    {"type": "text", "text": "List the coloured shapes in this image and their colours."}]}],
    "temperature": 0, "max_tokens": 64, "chat_template_kwargs": {"enable_thinking": False}}
r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
    data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=900)
j = json.load(r); json.dump(j, open(out, "w"), indent=1)
print(json.dumps(j.get("timings", {})), "|", j["choices"][0]["message"]["content"][:200].replace("\n", " "))
