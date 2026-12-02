#!/usr/bin/env python3
"""textcmp.py A.json B.json: per greedy prompt, the number of leading words the two texts share and their lengths."""
import json, sys
def g(p): return [x for x in json.load(open(p))["results"] if x["kind"] == "greedy"]
a, b = g(sys.argv[1]), g(sys.argv[2])
same = 0
for i, (x, y) in enumerate(zip(a, b)):
    wa, wb = x["text"].split(), y["text"].split()
    n = 0
    while n < min(len(wa), len(wb)) and wa[n] == wb[n]: n += 1
    ident = x["text"] == y["text"]; same += ident
    print(f"  prompt {i}: {'identical' if ident else f'first {n} words shared'} ({len(wa)} / {len(wb)} words)")
print(f"  {same}/{len(a)} identical")
