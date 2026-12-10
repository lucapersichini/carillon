"""Summary of qwen36-avx2-cost-local.sh output (PART 1 of qwen36-avx2-cost-local.txt): by pair, the AVX2 kernel's time over the VNNI kernel's. python qwen36-avx2-cost-summary.py FILE"""
import re, statistics, sys
read, sweep, key, plain = {}, {}, None, []
for line in open(sys.argv[1], encoding='utf-8', errors='replace'):
    if line.startswith('# PART 2'): break
    m = re.match(r'== pair (\d+) (read|sweep) kernel=(\w+)', line)
    if m: key = (int(m[1]), m[2], m[3]); continue
    if line.startswith('== check'): key = (0, 'read', 'plain'); continue
    m = re.match(r'rep \d+: (\d+) tokens in ([\d.]+) s', line)
    if m and key:
        if key[0] == 0: plain.append(int(m[1]) / float(m[2])); continue
        read.setdefault(key, []).append(float(m[2]))
    m = re.match(r'passes of\s+(\d+) row\(s\): ([\d.]+) ms a row; mixer ([\d.]+), experts ([\d.]+), sums\' work ([\d.]+)', line)
    if m and key: sweep[(key[0], int(m[1]), key[2])] = (float(m[2]), float(m[3]) + float(m[4]))
print('plain check, tokens/s on 512:', [round(p) for p in plain])
pairs = sorted({k[0] for k in read})
def show(name, get):
    ratios, a, b = [], [], []
    for p in pairs:
        v, x = get(p, 'vnni'), get(p, 'avx2')
        if v is None or x is None: continue
        a.append(v); b.append(x); ratios.append(x / v)
    print(f'{name:34} vnni best {min(a):.3f} mid {statistics.median(a):.3f} | avx2 best {min(b):.3f} mid {statistics.median(b):.3f} | avx2/vnni by pair mid {statistics.median(ratios):.2f}, best/best {min(b)/min(a):.2f}, pairs avx2 slower {sum(r>1 for r in ratios)}/{len(ratios)}  ' + ' '.join(f'{r:.2f}' for r in ratios))
show('read 2048, wall s', lambda p, k: min(read.get((p, 'read', k), []), default=None))
for rows in (1, 4, 32, 512):
    show(f'passes of {rows}: ms a row', lambda p, k: (sweep.get((p, rows, k)) or (None,))[0])
    show(f'passes of {rows}: mixer+experts', lambda p, k: (sweep.get((p, rows, k)) or (None, None))[1])
