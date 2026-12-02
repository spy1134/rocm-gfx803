#!/usr/bin/env python3
"""Rewrite a patch file: old header with the b12734 prefix and the NOT YET line, diff from a port-branch commit.
regen.py PATCHFILE COMMIT [--keep-header]   (run from the src tree)"""
import re, subprocess, sys
path, commit = sys.argv[1], sys.argv[2]
old = open(path).read()
hdr = old[: re.search(r"^(diff |--- a/)", old, re.M).start()]
if "--keep-header" not in sys.argv:
    hdr = re.sub(r"^llama\.cpp \(as fetched by Ollama v0\.35\.1, llama\.cpp b11232(?:,\s*applied\s+after\s+\d+)?\):\s*",
                 "llama.cpp (as fetched by Ollama v0.40.19, llama.cpp b12734): ", hdr, count=1, flags=re.S)
    # re-wrap the first paragraph to 76 columns
    first, rest = hdr.split("\n\n", 1)
    # a scope line ("gfx803-specific: ...", "Generic (all GPUs): ...") stays a line of its own
    m = re.search(r"^(gfx803-specific:|Generic \(all GPUs\):)", first, re.M)
    scope = ""
    if m:
        first, scope = first[: m.start()], "\n" + first[m.start():].rstrip("\n")
    words, lines, cur = first.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > 76:
            lines.append(cur); cur = w
        else:
            cur = (cur + " " + w) if cur else w
    lines.append(cur)
    hdr = "\n".join(lines) + scope + "\n\nNOT YET RE-VERIFIED ON REAL HARDWARE\n\n" + rest
diff = subprocess.run(["git", "show", "--format=", "--no-color", commit], capture_output=True, text=True, check=True).stdout
open(path, "w").write(hdr.rstrip("\n") + "\n\n" + diff)
