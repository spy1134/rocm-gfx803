#!/usr/bin/env python3
"""gen100.py SRCDIR 'TYPE:JMAX ...' COMMENTFILE: write SRCDIR/ggml/src/ggml-cuda/mmq-config-gcn4.cuh, the GCN table
of mmq-config-gcn.cuh renamed to ggml_cuda_mmq_get_config_gcn4 without the rows of TYPE wider than JMAX, with the
comment from COMMENTFILE on top."""
import re, sys
d = sys.argv[1] + '/ggml/src/ggml-cuda/'
caps = {t: int(j) for t, j in (x.split(':') for x in sys.argv[2].split())}
src = open(d + 'mmq-config-gcn.cuh').read()
src = src.replace('ggml_cuda_mmq_get_config_gcn(', 'ggml_cuda_mmq_get_config_gcn4(', 1)
out, dropped = [], 0
for line in src.split('\n'):
    m = re.match(r"\s*CASE\(GGML_TYPE_(\w+),\s*\d+,\s*\d+,\s*\d+,\s*(\d+),", line)
    if m and m.group(1) in caps and int(m.group(2)) > caps[m.group(1)]:
        dropped += 1
        continue
    out.append(line)
open(d + 'mmq-config-gcn4.cuh', 'w').write(open(sys.argv[3]).read() + '\n'.join(out))
print('dropped', dropped, 'rows')
