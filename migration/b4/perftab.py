#!/usr/bin/env python3
"""perftab.py LOG...: one line per test-backend-ops perf case of each log: label, op shape, us/run, FLOPS."""
import re, sys
for p in sys.argv[1:]:
    for line in open(p, errors='replace'):
        m = re.search(r"(MUL_MAT_ID|MUL_MAT|FLASH_ATTN_EXT|GATED_DELTA_NET)\((.*?)\):\s+(\d+) runs -\s+([0-9.]+) us/run.*?([0-9.]+) ([GT])FLOPS", line)
        if not m:
            continue
        args = dict(kv.split('=', 1) for kv in re.findall(r"(\w+=[^,\[\]]+|\w+=\[[^\]]*\])", m.group(2)))
        key = ','.join(f"{k}={args[k]}" for k in ('type_a', 'n_mats', 'n_used', 'b', 'm', 'n', 'k', 'hsk', 'nh', 'nr', 'kv', 'nb') if k in args)
        fl = float(m.group(5)) * (1 if m.group(6) == 'T' else 1e-3)
        print(f"{p.split('/')[-1]:28s} {m.group(1):12s} {key:60s} {float(m.group(4)):12.1f} us {fl:6.2f} TFLOPS")
