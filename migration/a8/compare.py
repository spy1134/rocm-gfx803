#!/usr/bin/env python3
"""compare.py REF=DIR NAME=DIR [NAME=DIR ...]: per-kernel code statistics (kmeta.sh's kernels.tsv) of several builds
of libggml-hip.so against a reference build (the 6.4.4 library), by kernel family.

A kernel counts as worse than the reference when its VGPRs allow fewer waves per SIMD, or, at the same occupancy, when
instructions + 4 x scratch instructions grow by more than 2%; better in the mirror case. These are static counts: a spill inside the main
loop costs far more than one in the epilogue, so a family flagged here is a candidate for a card measurement, not a
verdict. Options: --list N prints the N largest instruction regressions per family and build; --tsv FILE writes the
joined per-kernel table."""
import csv, re, sys, collections

T = {'2': 'Q4_0', '6': 'Q5_0', '8': 'Q8_0', '10': 'Q2_K', '11': 'Q3_K', '12': 'Q4_K', '13': 'Q5_K', '14': 'Q6_K',
     '20': 'IQ4_NL', '23': 'IQ4_XS', '1': 'F16', '30': 'BF16'}
TARGET_T = {'12', '13', '14', '8', '6', '23'}
TARGET_D = {'64', '128', '256', '512'}

def family(n):
    """(family, target): target marks the kernels the gate models (Gemma 4 26B, Qwen3.6 35B and the dense one, Qwen3.5
    9B) reach: their weight types, their head sizes, and the patched prompt and decode paths."""
    def t(m): return T.get(m, 'type' + m)
    if m := re.match(r'_ZL9mul_mat_qIL9ggml_type(\d+)E', n):
        return ('mmq ' + t(m.group(1)), m.group(1) in TARGET_T)
    if m := re.match(r'_ZL13mul_mat_vec_qIL9ggml_type(\d+)E', n):
        return ('mmvq ' + t(m.group(1)), m.group(1) in TARGET_T)
    if m := re.match(r'_ZL17mul_mat_vec_q_moeIL9ggml_type(\d+)E', n):
        return ('mmvq_moe ' + t(m.group(1)), m.group(1) in TARGET_T)
    if 'mul_mat_vec_q_group' in n: return ('mmvq group (122)', True)
    if m := re.match(r'_ZL15flash_attn_tileILi(\d+)ELi(\d+)E', n):
        return (f'fattn tile {m.group(1)}/{m.group(2)}', m.group(1) in TARGET_D and m.group(1) == m.group(2))
    if m := re.match(r'_ZL18flash_attn_ext_vecILi(\d+)E', n):
        return (f'fattn vec {m.group(1)}', m.group(1) in TARGET_D)
    if m := re.match(r'_ZL27flash_attn_gcn4_decode_q8_0ILi(\d+)E', n):
        return (f'gcn4 decode {m.group(1)} (102/144)', True)
    if 'flash_attn_gcn4_prompt' in n: return ('gcn4 prompt (129-131)', True)
    if 'flash_attn_stream_k_fixup' in n or 'flash_attn_combine' in n or 'flash_attn_mask_to' in n:
        return ('fattn fixup/combine/mask', True)
    if 'flash_attn_ext_f16' in n: return ('fattn mma f16', False)
    if 'mmid_f32_gemm' in n: return ('mmid_f32_gemm (118/148)', True)
    if re.search(r'dequantize_block\w*_ld|convert_unary', n): return ('prompt GEMM conversion (106)', True)
    if 'mul_mat_q_stream_k_fixup' in n: return ('mmq stream-k fixup', True)
    if 'gated_delta_net' in n: return ('gated_delta_net (114/117)', True)
    if 'ssm_conv' in n: return ('ssm_conv (115)', True)
    if 'moe_tail' in n: return ('moe_tail (116)', True)
    if 'moe_weighted_reduction' in n: return ('moe_weighted_reduction (119)', True)
    if re.search(r'quantize_q8_1|quantize_mmq_q8_1', n): return ('quantize q8_1 (111)', True)
    if re.search(r'rms_norm|norm_f32', n): return ('norms', True)
    if re.search(r'topk_moe|argsort|mm_ids_helper', n): return ('top-k / ids', True)
    if re.search(r'rope', n): return ('rope', True)
    if re.search(r'soft_max', n): return ('softmax', True)
    if re.search(r'k_get_rows|k_set_rows|cpy_|concat', n): return ('copies / rows', True)
    if re.search(r'k_bin_bcast|unary', n): return ('elementwise', True)
    if re.search(r'mul_mat_f|mul_mat_vec_f', n): return ('mmf / mmvf', False)
    return ('other', False)

def load(path):
    return {r['name']: {k: (int(v) if k != 'name' else v) for k, v in r.items()}
            for r in csv.DictReader(open(path), delimiter='\t')}

SW = 4  # weight of a scratch instruction against an ALU one: a memory round trip the wave has to wait for
def cost(k): return k['ins'] + SW * k['scratch_ins']
def worse(r, k):
    return k['waves'] < r['waves'] or (k['waves'] == r['waves'] and cost(k) > cost(r) * 1.02)
def better(r, k):
    return k['waves'] > r['waves'] or (k['waves'] == r['waves'] and cost(k) < cost(r) * 0.98)

args = [a for a in sys.argv[1:] if '=' in a]
nlist = int(sys.argv[sys.argv.index('--list') + 1]) if '--list' in sys.argv else 0
tsv = sys.argv[sys.argv.index('--tsv') + 1] if '--tsv' in sys.argv else None
names = [a.split('=', 1)[0] for a in args]
D = {a.split('=', 1)[0]: load(a.split('=', 1)[1].rstrip('/') + '/kernels.tsv') for a in args}
ref = names[0]; R = D[ref]
keys = sorted(set.intersection(*[set(d) for d in D.values()]))
print(f'kernels: ' + ', '.join(f'{n} {len(D[n])}' for n in names) + f'; in all builds {len(keys)}')
for n in names:
    miss = sorted(set(R) - set(D[n])) if n != ref else []
    extra = sorted(set(D[n]) - set(R)) if n != ref else []
    if miss or extra: print(f'  {n}: {len(miss)} reference kernels absent, {len(extra)} kernels not in the reference')

def tot(d, ks):
    return (sum(d[k]['ins'] for k in ks), sum(d[k]['scratch_ins'] for k in ks), sum(d[k]['scratch'] > 0 for k in ks),
            sum(d[k]['scratch'] for k in ks))
print('\n## Totals over the common kernels (instructions | scratch instructions | kernels with scratch | scratch B/lane summed)')
for n in names:
    i, s, ks, sb = tot(D[n], keys)
    w = sum(worse(R[k], D[n][k]) for k in keys) if n != ref else 0
    b = sum(better(R[k], D[n][k]) for k in keys) if n != ref else 0
    print(f'{n:8s} {i:10,d} | {s:8,d} | {ks:5d} | {sb:10,d}' + (f' | worse than {ref}: {w}, better: {b}' if n != ref else ''))

fams = collections.defaultdict(list); tgt = {}
for k in keys:
    f, t = family(k); fams[f].append(k); tgt[f] = tgt.get(f, False) or t
order = sorted(fams, key=lambda f: (not tgt[f], f))
print(f'\n## Families (* = reached by the three baseline models). Per build: instructions, scratch instructions, '
      f'kernels worse / better than {ref}')
hdr = f'{"family":34s} {"n":>4s} ' + ' '.join(f'{n:>27s}' for n in names)
print(hdr)
for f in order:
    ks = fams[f]; cells = []
    for n in names:
        i, s, _, _ = tot(D[n], ks)
        if n == ref: cells.append(f'{i:>11,d} {s:>7,d}        ')
        else: cells.append(f'{i:>11,d} {s:>7,d} {sum(worse(R[k], D[n][k]) for k in ks):>3d}/{sum(better(R[k], D[n][k]) for k in ks):<3d}')
    print(f'{("*" if tgt[f] else " ") + f:34s} {len(ks):4d} ' + ' '.join(f'{c:>27s}' for c in cells))

if nlist:
    print(f'\n## Largest regressions against {ref} in the target families (instructions, scratch instr, VGPRs, waves)')
    for f in order:
        if not tgt[f]: continue
        for n in names[1:]:
            ks = sorted([k for k in fams[f] if worse(R[k], D[n][k])],
                        key=lambda k: (D[n][k]['waves'] - R[k]['waves'], -(cost(D[n][k]) - cost(R[k]))))
            for k in ks[:nlist]:
                r, x = R[k], D[n][k]
                s = re.sub(r'(EvPK|EvP|Ev[A-Z0-9]).*', '', k)[:78]
                print(f'{f[:24]:24s} {n:6s} {r["ins"]:6d}->{x["ins"]:6d}  scr {r["scratch_ins"]:4d}->{x["scratch_ins"]:4d}  '
                      f'v {r["vgpr"]:3d}->{x["vgpr"]:3d}  w {r["waves"]}->{x["waves"]}  {s}')

if tsv:
    with open(tsv, 'w') as o:
        o.write('family\ttarget\tname\t' + '\t'.join(f'{n}_{c}' for n in names for c in ('ins', 'scratch_ins', 'scratch', 'vgpr', 'waves')) + '\n')
        for k in keys:
            f, _ = family(k)
            o.write(f'{f}\t{int(tgt[f])}\t{k}\t' + '\t'.join(str(D[n][k][c]) for n in names for c in ('ins', 'scratch_ins', 'scratch', 'vgpr', 'waves')) + '\n')
