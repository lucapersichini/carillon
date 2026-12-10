"""Summarises the ROWS EXPERIMENT of the ring: python summarize_rows.py RESULTS_DIR [NAME]   (the folder with ring-<NAME>-<node>.json of every node).
For every scenario: the kernel that really ran, the rows a pass, with or without the Mamba-2 states kept, the datagram payload, the mean pass over the passes that carried exactly that many rows (the ragged last pass leaves out), how it splits into
compute and exchange, the guesses that were not the model's own (a wrong kernel shows there), and whether every node gave the same tokens. Then, by kernel, the line pass = a + b * (rows - 1), the AVX-512 VNNI kernel against AVX2 row by row,
what keeping the states costs, and what the datagram size does."""
import json
import statistics
import sys
from pathlib import Path

d = Path(sys.argv[1])
name = sys.argv[2] if len(sys.argv) > 2 else 'nemotron-ring-1'
files = sorted(d.glob('ring-%s-*.json' % name), key=lambda p: int(p.stem.rsplit('-', 1)[1]))
nodes = [json.loads(f.read_text()) for f in files]
print('nodes with a result:', len(nodes), 'of', nodes[0]['nodes'] if nodes else '?')
if not nodes:
    sys.exit(1)
print('integer kernel by node (CPU flags avx_vnni / avx512_vnni):', sorted({(n.get('int_kernel'), n.get('cpu_has_avx_vnni'), n.get('cpu_has_avx512_vnni')) for n in nodes}, key=str))
names = [s['name'] for s in nodes[0]['scenarios']]
by = {s: [next(x for x in n['scenarios'] if x['name'] == s) for n in nodes] for s in names}
rows_of = {}
table = {}
print('\n%-22s %-8s %4s %-4s %6s %6s | %8s %8s %8s | %6s %5s' % ('scenario', 'kernel', 'rows', 'rec', 'dgram', 'passes', 'pass ms', 'compute', 'exchange', 'misses', 'agree'))
for s in names:
    runs = by[s]
    force = runs[0].get('force')
    rows = force['rows'] if force else 1
    agree = all(r['tokens'] == runs[0]['tokens'] for r in runs)
    # the passes with exactly `rows` rows, node by node, then the mean over nodes; the slowest node sets a layer's time, so the compute is also given for the slowest
    w, c, e, count = [], [], [], 0
    for r in runs:
        det = [p for p in r['pass_detail'] if p[0] == rows]
        count = len(det)
        if det:
            w.append(statistics.mean(p[1] for p in det)); c.append(statistics.mean(p[2] for p in det)); e.append(statistics.mean(p[3] for p in det))
    wall, comp, exch = (statistics.mean(x) if x else float('nan') for x in (w, c, e))
    misses = sum(r.get('oracle_misses', 0) for r in runs)
    kernel = runs[0].get('kernel', '?')
    rec = ('yes' if force['record'] else 'no') if force else '-'
    table[s] = dict(kernel=kernel, rows=rows, rec=rec, dgram=runs[0].get('datagram'), wall=wall, comp=comp, exch=exch, count=count, misses=misses, agree=agree, runs=runs)
    print('%-22s %-8s %4d %-4s %6s %6d | %8.1f %8.1f %8.1f | %6d %5s' % (s, kernel, rows, rec, runs[0].get('datagram'), count, wall, comp, exch, misses, 'yes' if agree else 'NO'))


def fit(points):
    xs = [p[0] - 1 for p in points]; ys = [p[1] for p in points]
    n = len(xs)
    if n < 2:
        return float('nan'), float('nan')
    mx, my = sum(xs) / n, sum(ys) / n
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - b * mx, b


print('\nthe line pass = a + b * (rows - 1), without the states kept (ms):')
for kernel in sorted({t['kernel'] for t in table.values() if t['rec'] == 'no'}):
    pts = [t for k, t in table.items() if t['kernel'] == kernel and t['rec'] == 'no' and k.startswith('rows-') and not k.endswith('again')]
    for label, key in (('pass', 'wall'), ('compute', 'comp'), ('exchange', 'exch')):
        a, b = fit([(t['rows'], t[key]) for t in pts])
        print('  %-8s %-8s a %6.2f   b %6.2f an extra row' % (kernel, label, a, b))
print('\nthe kernels side by side, row by row (pass ms, compute ms; the second kernel against the first):')
for rows in (1, 2, 3, 4, 6, 8):
    a = table.get('rows-avx2-r%d' % rows); v = table.get('rows-vnni-r%d' % rows)
    if a and v:
        print('  rows %d: %s %6.1f / %6.1f   %s %6.1f / %6.1f   compute ratio %.3f, pass ratio %.3f' % (rows, a['kernel'], a['wall'], a['comp'], v['kernel'], v['wall'], v['comp'], v['comp'] / a['comp'], v['wall'] / a['wall']))
for tag in ('r1-again',):
    a = table.get('rows-avx2-' + tag); v = table.get('rows-vnni-' + tag)
    if a and v:
        print('  %s (the order effect): %s %.1f / %.1f   %s %.1f / %.1f' % (tag, a['kernel'], a['wall'], a['comp'], v['kernel'], v['wall'], v['comp']))
print('\nwhat keeping the Mamba-2 states costs (the rollback that never happens), pass ms without -> with:')
for kernel in ('avx2', 'vnni'):
    for rows in (2, 4, 8):
        n = table.get('rows-%s-r%d' % (kernel, rows)); r = table.get('rows-%s-r%d-rec' % (kernel, rows))
        if n and r:
            print('  %-5s rows %d: %6.1f -> %6.1f (compute %.1f -> %.1f)' % (kernel, rows, n['wall'], r['wall'], n['comp'], r['comp']))
print('\nthe datagram payload (pass ms, exchange ms; kernel vnni):')
for rows in (1, 4):
    base_row = table.get('rows-vnni-r%d' % rows)
    items = [(1400, table.get('dgram-1400-r%d' % rows)), (base_row['dgram'] if base_row else 0, base_row), (30000, table.get('dgram-30000-r%d' % rows))]
    print('  rows %d: ' % rows + '   '.join('%d: %.1f / %.1f' % (b, t['wall'], t['exch']) for b, t in items if t))
print('\nwhere an extra row goes, by kind of layer (compute ms of a pass of R rows, mean over all passes of the scenario; kernel vnni, no states):')
print('  %-6s ' % 'rows' + ' '.join('%-26s' % k for k in ('Mamba-2 c/x', 'experts c/x', 'attention c/x')))
for rows in (1, 2, 3, 4, 6, 8):
    t = table.get('rows-vnni-r%d' % rows)
    if t:
        pp = lambda k, sub: statistics.mean(r['per_pass_ms'][k][sub] for r in t['runs'])
        print('  %-6d ' % rows + ' '.join('%-26s' % ('%.2f / %.2f' % (pp(k, 'compute'), pp(k, 'exchange'))) for k in ('mamba', 'moe', 'attention')))
print('\nretransmitted datagrams of all links, by scenario:')
print('  ' + ', '.join('%s %d' % (s, sum(l['retransmitted'] for r in by[s] for l in r['links'])) for s in names[:1] + names[-3:]))
