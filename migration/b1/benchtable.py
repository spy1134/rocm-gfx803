#!/usr/bin/env python3
"""benchtable.py DIR LABEL...: one Markdown row per llmbench/np2 result in DIR, in BASELINE.md's columns (generation of
the greedy set, 2k and 8k prompt read / generation) plus the md5 of the six greedy texts (md5 of json.dumps of the
list, first 12 hex digits, as BASELINE.md)."""
import hashlib, json, pathlib, sys

d = pathlib.Path(sys.argv[1])


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


for label in sys.argv[2:]:
    r = json.load(open(d / f"{label}.json"))["results"]
    g = [x for x in r if x["kind"] == "greedy"]
    p2 = [x for x in r if x["kind"] == "p2k"]
    p8 = [x for x in r if x["kind"] == "p8k"]
    md5 = hashlib.md5(json.dumps([x["text"] for x in g]).encode()).hexdigest()[:12]
    dn = sum(x.get("draft_n") or 0 for x in r)
    da = sum(x.get("draft_n_accepted") or 0 for x in r)
    acc = f" ({100 * da / dn:.0f}% accepted)" if dn else ""
    print(f"| {label}{acc} | {mean([x['tg'] for x in g]):.2f} | {mean([x['pp'] for x in p2]):.1f} / {mean([x['tg'] for x in p2]):.2f} "
          f"| {mean([x['pp'] for x in p8]):.1f} / {mean([x['tg'] for x in p8]):.2f} | {md5} |")
