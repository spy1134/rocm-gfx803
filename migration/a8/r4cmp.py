#!/usr/bin/env python3
"""r4cmp.py ops|q4k|e2e OUTDIR NAME=LABEL[,LABEL...] [NAME=...]: side-by-side tables for r4-card.sh, no card.
r4cmp.py static REF=LOOPS.tsv NAME=LOOPS.tsv [...] [--check NAME,...]: allloops.py tables of several builds of
libggml-hip.so against the 6.4.4 build (REF).

Each NAME is one build (an image); its LABELs are the rounds of the same step, averaged (op times: mean; request
times: the fastest round, so one stalled request does not move a row; a '*' marks a request whose rounds differ by
more than 1.5x, the intermittent 2-3 s stall). Ratios are against the first NAME.
  ops  test-backend-ops perf logs OUTDIR/tbo-LABEL.full.log: every case, time per run.
  q4k  the same logs, MUL_MAT q4_K 14336x4096 at the column counts of the Q4_K MMQ J16 regression, against the
       variant-d proof run (libggml-hip.so with the sdwa feature off for the Q4_K file, LLVM without patch 0010).
       Exit 1 when the first NAME is more than 25% slower than variant d at any of 9-33 columns.
  static  the Q4_K MMQ J16 kernels (the four with code; the others are stubs) side by side: instructions, scratch
       instructions, and their innermost loops (summed, and the largest = the k01 loop of the dot product). A
       --check build fails when a J16 kernel's innermost loops spill more than the 6.4.4 build's (plus 8, the noise
       of a slightly different schedule) or its largest loop is more than 10% longer; exit 1 then. Also totals over
       every kernel: innermost-loop cost (instructions + 4 x scratch instructions) and kernels with scratch code.
  e2e  llmbench steps: prompt read time per request from OUTDIR/srv-LABEL.log, and the SUMMARY line of
       OUTDIR/LABEL.log (generation over the greedy set, 2k and 8k reads)."""
import re, statistics, sys

mode = sys.argv[1]
if mode == 'static':
    import csv
    argv = sys.argv[2:]
    check = set()
    if '--check' in argv:
        i = argv.index('--check'); check = set(argv[i + 1].split(',')); del argv[i:i + 2]
    tabs = []
    for a in argv:
        n, p = a.split('=', 1)
        tabs.append((n, {r['name']: r for r in csv.DictReader(open(p), delimiter='\t')}))
    J16 = '_ZL9mul_mat_qIL9ggml_type12ELi16E'
    ref = tabs[0][1]
    names = sorted(k for k in ref if k.startswith(J16) and int(ref[k]['ins']) > 100)
    bad = 0
    cols = ('ins', 'scratch', 'inner_ins', 'inner_scratch', 'hot_ins', 'hot_scratch')
    print('Q4_K MMQ J16 kernels (fallback / fusion / tiling flags from the name): ' + ' | '.join(cols))
    for k in names:
        m = re.match(J16 + r'Lb(\d)EL9ggml_prec\d+ELb(\d)ELb(\d)E', k)
        print('  fallback=%s fusion=%s tiling=%s' % m.groups() if m else '  ' + k[:100])
        for n, t in tabs:
            r = t.get(k)
            if r is None:
                print(f'    {n:>6}  missing'); bad += n in check; continue
            flag = ''
            if n in check:
                rf = ref[k]
                if (int(r['inner_scratch']) > int(rf['inner_scratch']) + 8
                        or int(r['hot_ins']) > 1.10 * int(rf['hot_ins'])):
                    flag = '  WORSE THAN 6.4.4'; bad += 1
            print(f'    {n:>6}  ' + '  '.join(f'{int(r[c]):6d}' for c in cols) + flag)
    print('\nall kernels: innermost-loop cost (ins + 4 x scratch) summed | kernels with scratch code')
    for n, t in tabs:
        cost = sum(int(r['inner_ins']) + 4 * int(r['inner_scratch']) for r in t.values())
        print(f'  {n:>6}  {cost:10d}  {sum(1 for r in t.values() if int(r["scratch"]) > 0):6d}')
    if check:
        print(f'STATIC {"PASS" if bad == 0 else "FAIL"} ({",".join(sorted(check))}): {bad} Q4_K J16 kernel(s) worse than 6.4.4')
    sys.exit(1 if bad else 0)
out = sys.argv[2]
groups = []
for a in sys.argv[3:]:
    n, ls = a.split('=', 1)
    groups.append((n, [l for l in ls.split(',') if l]))

def read(path):
    try:
        return re.sub(r'\x1b\[[0-9;]*m', '', open(path, errors='replace').read())
    except FileNotFoundError:
        return None

PERF = re.compile(r'^\s*([A-Z_0-9]+\(.*?\)):\s+\d+ runs -\s+([0-9.]+) us/run', re.M)

def perf(labels):
    acc = {}
    for l in labels:
        t = read(f'{out}/tbo-{l}.full.log')
        if t is None:
            continue
        for case, us in PERF.findall(t):
            acc.setdefault(case, []).append(float(us))
    return {k: statistics.mean(v) for k, v in acc.items()}

def ratio(a, b):
    return f'{a / b:6.2f}' if a and b else '     -'

if mode in ('ops', 'q4k'):
    tabs = [(n, perf(ls)) for n, ls in groups]
    if mode == 'ops':
        cases = sorted({c for _, t in tabs for c in t}, key=lambda c: (c.split('(')[0], c))
        print('  '.join(f'{n:>11}' for n, _ in tabs) + '  ' + '  '.join(f'{n}/{tabs[0][0]}' for n, _ in tabs[1:]) + '  case')
        for c in cases:
            v = [t.get(c) for _, t in tabs]
            print('  '.join(f'{x:11.2f}' if x else f'{"-":>11}' for x in v) + '  '
                  + '  '.join(ratio(x, v[0]) for x in v[1:]) + '  ' + c)
        sys.exit(0)
    D = {9: 1011.34, 16: 1023.08, 17: 1923.02, 32: 1950.43, 33: 2707.92}
    bad = 0
    print(f'{"n":>4}  ' + '  '.join(f'{n:>10}' for n, _ in tabs) + '  variant-d  first/d')
    for n in (8, 9, 16, 17, 32, 33, 512):
        # 512 columns: the 6.4.4 table only times the transposed shape there; both are listed
        keys = [f'm=14336,n={n},k=4096', f'm=4096,n={n},k=14336']
        for k in keys:
            v = [next((us for c, us in t.items() if c.startswith('MUL_MAT(type_a=q4_K,type_b=f32,' + k + ',')), None)
                 for _, t in tabs]
            if not any(v):
                continue
            d = D.get(n) if k.startswith('m=14336') else None
            flag = ''
            if d is not None:
                if v[0] is None or v[0] > 1.25 * d:
                    flag = '  SLOW'; bad += 1
            print(f'{n:4d}  ' + '  '.join(f'{x:10.1f}' if x else f'{"-":>10}' for x in v)
                  + f'  {d if d else "":>9}  {ratio(v[0], d) if d else "":>6}{flag}  {k}')
    print(f'Q4K {"PASS" if bad == 0 else "FAIL"}: {bad} of 5 shapes (14336x4096, 9-33 columns) over 1.25x variant d')
    sys.exit(1 if bad else 0)

if mode == 'e2e':
    PROMPT = re.compile(r'prompt eval time = +([0-9.]+) ms / +(\d+) tokens')
    SUMM = re.compile(r'SUMMARY gen \(greedy set\) ([0-9.]+) tok/s \| p2k prompt ([0-9.]+) tok/s.*?gen ([0-9.]+) \| '
                      r'p8k prompt ([0-9.]+) tok/s.*?gen ([0-9.]+)')
    reqs, summ = [], []
    for n, ls in groups:
        per = []
        s = []
        for l in ls:
            t = read(f'{out}/srv-{l}.log')
            if t:
                per.append([(int(m.group(2)), float(m.group(1))) for m in PROMPT.finditer(t)])
            t = read(f'{out}/{l}.log')
            if t and (m := SUMM.search(t)):
                s.append([float(x) for x in m.groups()])
        reqs.append(per)
        summ.append([statistics.mean(c) for c in zip(*s)] if s else None)
    print('prompt read per request, ms (fastest round; * = rounds differ > 1.5x); ratio = NAME / ' + groups[0][0])
    print(f'{"tokens":>7}  ' + '  '.join(f'{n:>10}' for n, _ in groups) + '  ' + '  '.join(f'{n}/{groups[0][0]}' for n, _ in groups[1:]))
    nreq = min((len(r) for per in reqs for r in per), default=0)
    for i in range(nreq):
        toks = reqs[0][0][i][0] if reqs[0] else 0
        v = [min(r[i][1] for r in per) if per else None for per in reqs]
        st = ['*' if per and max(r[i][1] for r in per) > 1.5 * min(r[i][1] for r in per) else ' ' for per in reqs]
        print(f'{toks:7d}  ' + '  '.join(f'{x:9.1f}{m}' if x else f'{"-":>10}' for x, m in zip(v, st)) + '  '
              + '  '.join(ratio(x, v[0]) for x in v[1:]))
    print('\nSUMMARY means: gen greedy set tok/s | p2k prompt tok/s, gen | p8k prompt tok/s, gen')
    for (n, ls), s in zip(groups, summ):
        print(f'{n:>10}  ' + ('  '.join(f'{x:7.2f}' for x in s) if s else 'missing') + f'   ({",".join(ls)})')
    sys.exit(0)
sys.exit(f'unknown mode {mode}')
