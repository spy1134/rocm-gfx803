#!/usr/bin/env python3
"""mmqregs.py NOTES [TYPE...]: VGPR count, spill count and scratch size of every mul_mat_q kernel in an
llvm-readelf --notes dump of the gfx803 code objects, one line per (type, J, fallback, variant)."""
import re, subprocess, sys
TYPES = {2: 'q4_0', 3: 'q4_1', 6: 'q5_0', 7: 'q5_1', 8: 'q8_0', 10: 'q2_K', 11: 'q3_K', 12: 'q4_K', 13: 'q5_K',
         14: 'q6_K', 16: 'iq2_xxs', 17: 'iq2_xs', 18: 'iq3_xxs', 19: 'iq1_s', 20: 'iq4_nl', 21: 'iq3_s', 22: 'iq2_s',
         23: 'iq4_xs', 29: 'iq1_m', 39: 'mxfp4', 40: 'nvfp4'}
text = open(sys.argv[1]).read()
want = set(sys.argv[2:])
rows = []
for ent in re.split(r"\n  - \.", text):
    n = re.search(r"\n\s+\.name:\s+(\S+)", "\n" + ent)
    v = re.search(r"\.vgpr_count:\s+(\d+)", ent)
    if not n or not v or 'mul_mat_q' not in n.group(1):
        continue
    sp = re.search(r"\.vgpr_spill_count:\s+(\d+)", ent)
    pr = re.search(r"\.private_segment_fixed_size:\s+(\d+)", ent)
    rows.append((n.group(1), int(v.group(1)), int(sp.group(1)) if sp else 0, int(pr.group(1)) if pr else 0))
dem = subprocess.run(['c++filt'], input="\n".join(r[0] for r in rows), capture_output=True, text=True).stdout.split("\n")
out = []
for (name, vg, sp, pr), d in zip(rows, dem):
    m = re.match(r"void mul_mat_q<\(ggml_type\)(\d+), (\d+), (true|false), \(ggml_prec\)\d+, (true|false), (true|false)>", d)
    if not m:
        continue
    t = TYPES.get(int(m.group(1)), m.group(1))
    if want and t not in want:
        continue
    out.append((t, int(m.group(2)), m.group(3), m.group(4) + '/' + m.group(5), vg, sp, pr))
for r in sorted(out):
    print(f"{r[0]:8s} J={r[1]:3d} fallback={r[2]:5s} {r[3]:11s} vgpr {r[4]:4d} spill {r[5]:5d} scratch {r[6]:6d}")
