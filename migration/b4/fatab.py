#!/usr/bin/env python3
"""fatab.py LOG...: FLASH_ATTN_EXT perf cases of multi.sh step logs, one row per shape, us/run per library."""
import re, sys, collections
tab, libs = collections.OrderedDict(), []
for p in sys.argv[1:]:
    lib = None
    for line in open(p, errors='replace'):
        m = re.match(r"=== LIB (\S+) load before", line)
        if m:
            lib = m.group(1); libs.append(lib) if lib not in libs else None; continue
        m = re.search(r"FLASH_ATTN_EXT\(hsk=(\d+),hsv=\d+,nh=(\d+),nr23=\[(\d+),\d+\],kv=(\d+),nb=(\d+),mask=(\d).*?type_K=(\w+).*?([0-9.]+) us/run", line)
        if m:
            key = f"hs{m.group(1)} nh{m.group(2)} gqa{m.group(3)} kv{m.group(4)} nb{m.group(5)} mask{m.group(6)} {m.group(7)}"
            tab.setdefault(key, {})[lib] = float(m.group(8))
print(f"{'shape':42s} " + " ".join(f"{l:>10s}" for l in libs))
for k, v in tab.items():
    print(f"{k:42s} " + " ".join(f"{v.get(l, float('nan')):10.1f}" for l in libs))
