#!/usr/bin/env python3
# allloops.py DISASM OUT.tsv : one pass over an llvm-objdump disassembly (kmeta.sh's disasm.txt); per kernel (first
# copy only): instructions, scratch instructions, and the innermost loops (backward branches whose range holds no
# other loop) with >= 64 instructions: count, summed instructions / scratch / s_waitcnt over them, and the largest one.
import re, sys
out = open(sys.argv[2], 'w')
out.write('name\tins\tscratch\tn_inner\tinner_ins\tinner_scratch\tinner_wait\thot_ins\thot_scratch\thot_wait\n')
seen = set()
def finish(name, ins):
    if not name or name in seen or not ins: return
    seen.add(name)
    a0 = ins[0][0]; idx = {a: i for i, (a, _) in enumerate(ins)}
    loops = []
    for i, (a, t) in enumerate(ins):
        if 'branch' not in t.split()[0]: continue
        m = re.search(r'\+0x([0-9a-f]+)>', t)
        if not m: continue
        tg = a0 + int(m.group(1), 16)
        if tg <= a and tg in idx: loops.append((idx[tg], i))
    loops = sorted(set(loops))
    inner = [l for l in loops if not any(o != l and l[0] <= o[0] and o[1] <= l[1] for o in loops)]
    tot_s = sum(1 for _, t in ins if t.startswith(('buffer_load', 'buffer_store')))
    rows = []
    for s, e in inner:
        if e - s + 1 < 64: continue
        body = [t for _, t in ins[s:e+1]]
        rows.append((len(body), sum(1 for t in body if t.startswith(('buffer_load', 'buffer_store'))),
                     sum(1 for t in body if t.startswith('s_waitcnt'))))
    hot = max(rows) if rows else (0, 0, 0)
    out.write('\t'.join(map(str, [name, len(ins), tot_s, len(rows), sum(r[0] for r in rows), sum(r[1] for r in rows),
                                  sum(r[2] for r in rows), *hot])) + '\n')
name = None; ins = []
for line in open(sys.argv[1], errors='replace'):
    m = re.match(r'^(?:[0-9a-f]+ )?<([^>]+)>:\s*$', line)
    if m:
        finish(name, ins); name = m.group(1); ins = []; continue
    if line.startswith('Disassembly'):
        finish(name, ins); name = None; ins = []; continue
    if name is None: continue
    mm = re.search(r'//\s*([0-9A-Fa-f]+):', line)
    if not mm: continue
    t = line.split('//')[0].strip()
    if not t or t.startswith('s_code_end'): continue
    ins.append((int(mm.group(1), 16), t + ' ' + line[line.find('<'):] if '<' in line else t))
finish(name, ins)
