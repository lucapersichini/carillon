"""Summarises the RE-MEASURE (make_default_scenarios.py): python summarize_default.py RESULTS_DIR [NAME]. The default (busy polling on) against off, pair by pair: the one-row pass three times, the guess passes with the states kept, the exchange step alone."""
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
print('integer kernel by node:', sorted({n.get('int_kernel') for n in nodes}, key=str), '| busy polling taken by the system:', sorted({(n.get('busy_poll_default') or {}).get('applied') for n in nodes}, key=str))
names = [s['name'] for s in nodes[0]['scenarios']]
by = {s: [next(x for x in n['scenarios'] if x['name'] == s) for n in nodes] for s in names}
table = {}
print('\n%-22s %4s | %8s %8s %8s | %6s %5s' % ('scenario', 'rows', 'pass ms', 'compute', 'exchange', 'misses', 'agree'))
for s in names:
    runs = by[s]
    if runs[0].get('ping'):
        continue
    force = runs[0].get('force')
    rows = force['rows'] if force else 1
    w, c, e = [], [], []
    for r in runs:
        det = [p for p in r['pass_detail'] if p[0] == rows]
        if det:
            w.append(statistics.mean(p[1] for p in det)); c.append(statistics.mean(p[2] for p in det)); e.append(statistics.mean(p[3] for p in det))
    table[s] = dict(wall=statistics.mean(w), comp=statistics.mean(c), exch=statistics.mean(e))
    print('%-22s %4d | %8.1f %8.1f %8.1f | %6d %5s' % (s, rows, table[s]['wall'], table[s]['comp'], table[s]['exch'], sum(r.get('oracle_misses', 0) for r in runs), 'yes' if all(r['tokens'] == runs[0]['tokens'] for r in runs) else 'NO'))
print('\ndefault (busy polling on) against off, pass ms / exchange ms:')
gains = []
for i in (1, 2, 3):
    a, b = table.get('rows-r1-default-%d' % i), table.get('rows-r1-off-%d' % i)
    if a and b:
        gains.append(b['wall'] - a['wall'])
        print('  one row, pair %d: on %.1f / %.1f   off %.1f / %.1f   (off - on = %.1f ms)' % (i, a['wall'], a['exch'], b['wall'], b['exch'], b['wall'] - a['wall']))
if gains:
    on = statistics.mean(table['rows-r1-default-%d' % i]['wall'] for i in (1, 2, 3)); off = statistics.mean(table['rows-r1-off-%d' % i]['wall'] for i in (1, 2, 3))
    print('  one row, mean of the three: on %.2f ms (%.1f tokens a second)   off %.2f ms (%.1f tokens a second)' % (on, 1000 / on, off, 1000 / off))
for rows in (4, 8):
    a, b = table.get('rows-r%d-rec-default' % rows), table.get('rows-r%d-rec-off' % rows)
    if a and b:
        print('  %d rows, states kept: on %.1f / %.1f   off %.1f / %.1f' % (rows, a['wall'], a['exch'], b['wall'], b['exch']))
print('\nthe exchange step alone (microseconds a swap, median over nodes of each node\'s p50; p10 / p90 in brackets):')
for s in names:
    runs = by[s]
    if not runs[0].get('ping'):
        continue
    print('  %s' % s)
    for entry in runs[0]['ping']:
        key = (entry['distance'], entry['bytes'])
        vals = [next(p for p in r['ping'] if (p['distance'], p['bytes']) == key) for r in runs]
        print('    distance %2d, %6d bytes: p50 %6.1f  (p10 %5.1f, p90 %5.1f)' % (key[0], key[1], statistics.median(v['p50_us'] for v in vals), statistics.median(v['p10_us'] for v in vals), statistics.median(v['p90_us'] for v in vals)))
