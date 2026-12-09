#!/bin/bash
# kmeta.sh DIR: per-kernel code statistics of every gfx803 kernel in DIR/libggml-hip.so (run inside a ROCm 10.2
# toolchain container: its offload bundler reads both the compressed bundles of 10.2 and the plain ones of 6.4.4).
# DIR/kernels.tsv: name, instructions, VGPRs, SGPRs, VGPR spills, SGPR spills, scratch bytes per lane, scratch
# instructions (buffer_load/store: on gfx803 llama.cpp reaches global memory through flat instructions only, so every
# buffer access is a spill or a private array), LDS bytes, waves per SIMD the VGPRs allow, copies (a
# kernel compiled in more than one translation unit is listed once, with the largest instruction count).
set -e
cd "$1"
rm -rf co; mkdir co
objcopy --dump-section .hip_fatbin=fatbin libggml-hip.so
python3 - <<'PY'
import re
d = open('fatbin', 'rb').read()
offs = [m.start() for m in re.finditer(rb'__CLANG_OFFLOAD_BUNDLE__|CCOB', d)] + [len(d)]
for n, (a, b) in enumerate(zip(offs, offs[1:])):
    open(f'co/b{n:04d}.bin', 'wb').write(d[a:b])
print(len(offs) - 1, 'bundles')
PY
for f in co/b*.bin; do
  /opt/rocm/llvm/bin/clang-offload-bundler --unbundle --type=o --input="$f" \
    --targets=hipv4-amdgcn-amd-amdhsa--gfx803 --output="${f%.bin}.co" 2>/dev/null || true
done
n=$(find co -name '*.co' -size +0 | wc -l); [ "$n" -gt 0 ] || { echo "no gfx803 code objects" >&2; exit 1; }
for f in co/*.co; do [ -s "$f" ] && /opt/rocm/llvm/bin/llvm-readelf --notes "$f"; done > notes.txt
for f in co/*.co; do [ -s "$f" ] && /opt/rocm/llvm/bin/llvm-objdump -d --no-show-raw-insn --no-leading-addr "$f"; done > disasm.txt
python3 - <<'PY'
import re, collections
meta = collections.defaultdict(list)
for blk in re.split(r'\n  - \.', open('notes.txt').read()):
    m = re.search(r'\n\s+\.name:\s+(\S+)', blk)
    if not m or not re.search(r'\.kernarg_segment_size', blk): continue
    g = lambda k: int(mm.group(1)) if (mm := re.search(r'\n\s+\.' + k + r':\s+(\d+)', blk)) else -1
    meta[m.group(1)].append(dict(vgpr=g('vgpr_count'), sgpr=g('sgpr_count'), vspill=g('vgpr_spill_count'),
        sspill=g('sgpr_spill_count'), scratch=g('private_segment_fixed_size'), lds=g('group_segment_fixed_size')))
code = collections.defaultdict(list); cur = None; ins = scr = 0
def flush():
    if cur: code[cur].append((ins, scr))
for line in open('disasm.txt', errors='replace'):
    m = re.match(r'^(?:[0-9a-f]+ )?<([^>]+)>:\s*$', line)
    if m:
        flush(); cur = m.group(1); ins = scr = 0; continue
    if cur is None: continue
    s = line.strip()
    if not s or s.startswith(('Disassembly', ';')) or s.endswith(':'): continue
    if s.startswith('s_code_end'): continue
    ins += 1
    if s.startswith(('buffer_load', 'buffer_store')): scr += 1
flush()
def waves(v):
    return min(10, 256 // max(4, -(-max(v, 1) // 4) * 4))
with open('kernels.tsv', 'w') as f:
    f.write('name\tins\tvgpr\tsgpr\tvgpr_spill\tsgpr_spill\tscratch\tscratch_ins\tlds\twaves\tcopies\n')
    for k in sorted(meta):
        cs = code.get(k, [(0, 0)])
        i = max(range(len(cs)), key=lambda j: cs[j][0])
        md = max(meta[k], key=lambda d: (d['scratch'], d['vgpr']))
        f.write('\t'.join(map(str, [k, cs[i][0], md['vgpr'], md['sgpr'], md['vspill'], md['sspill'], md['scratch'],
                                    cs[i][1], md['lds'], waves(md['vgpr']), len(meta[k])])) + '\n')
print(len(meta), 'kernels')
PY
rm -rf co fatbin
