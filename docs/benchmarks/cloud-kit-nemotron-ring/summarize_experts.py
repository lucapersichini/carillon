"""Summarises the CLOUD CHECK of the compute levers (make_experts_scenarios.py): python summarize_experts.py RESULTS_DIR [NAME]. For each pair (experts on 1 thread against 2 at 1, 2, 4, 8 rows; the kernel's 4 inputs at a time against 2 at 1 and 4 rows):
the pass (mean of the passes of exactly that many rows, mean over the nodes) of each of the four runs in the order they ran, the means, the difference, and the compute and exchange parts."""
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
print('kernel:', sorted({n.get('int_kernel') for n in nodes}, key=str), '| busy polling taken:', sorted({(n.get('busy_poll_default') or {}).get('applied') for n in nodes}, key=str))
names = [s['name'] for s in nodes[0]['scenarios']]
res = {}
print('\n%-22s %4s | %8s %8s %8s %8s | %6s %5s' % ('scenario', 'rows', 'pass ms', 'compute', 'exchange', 'p90', 'misses', 'agree'))
for s in names:
    runs = [next(x for x in n['scenarios'] if x['name'] == s) for n in nodes]
    force = runs[0].get('force')
    rows = force['rows'] if force else 1
    w, c, e, p90 = [], [], [], []
    for r in runs:
        det = [p for p in r['pass_detail'] if p[0] == rows]
        walls = sorted(p[1] for p in det)
        w.append(statistics.mean(walls)); c.append(statistics.mean(p[2] for p in det)); e.append(statistics.mean(p[3] for p in det)); p90.append(walls[int((len(walls) - 1) * 0.9)])
    res[s] = dict(rows=rows, wall=statistics.mean(w), comp=statistics.mean(c), exch=statistics.mean(e))
    print('%-22s %4d | %8.1f %8.1f %8.1f %8.1f | %6d %5s' % (s, rows, res[s]['wall'], res[s]['comp'], res[s]['exch'], statistics.mean(p90), sum(r.get('oracle_misses', 0) for r in runs), 'yes' if all(r['tokens'] == runs[0]['tokens'] for r in runs) else 'NO'))


def pair(rows, a, b, label_a, label_b):
    on_a = [res['rows-r%d-%s-%d' % (rows, a, i)] for i in (1, 2)]
    on_b = [res['rows-r%d-%s-%d' % (rows, b, i)] for i in (1, 2)]
    ma, mb = statistics.mean(x['wall'] for x in on_a), statistics.mean(x['wall'] for x in on_b)
    ca, cb = statistics.mean(x['comp'] for x in on_a), statistics.mean(x['comp'] for x in on_b)
    print('  rows %d: %s %s (mean %.1f, compute %.1f)   %s %s (mean %.1f, compute %.1f)   %s - %s = %.1f ms (%.1f percent), compute %.1f' % (
        rows, label_a, ' '.join('%.1f' % x['wall'] for x in on_a), ma, ca, label_b, ' '.join('%.1f' % x['wall'] for x in on_b), mb, cb, label_a, label_b, ma - mb, 100 * (ma - mb) / ma, ca - cb))


print('\nthe experts of a layer on one thread against two (pass ms; the states kept from 2 rows):')
for rows in (1, 2, 4, 8):
    pair(rows, 'ep1', 'ep2', '1 thread', '2 threads')
print('\nthe integer kernel, 4 inputs at a time against 2 (pass ms, no states kept at 1 row, kept at 4):')
for rows in (1, 4):
    pair(rows, 'chunk4', 'chunk2', 'chunk 4', 'chunk 2')
