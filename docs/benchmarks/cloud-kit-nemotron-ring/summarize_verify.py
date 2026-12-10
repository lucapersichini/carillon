"""Summarises the VERIFICATION run (make_verify_scenarios.py): python summarize_verify.py RESULTS_DIR [NAME]. The ping scenarios by message size and partner (the exchange step alone), then the forced-row scenarios (the pass of exactly R rows, compute and
exchange), busy polling on against off, the states kept against not kept (PERF-218: +7.5 / +10.1 / +19.5 ms a pass at 2 / 4 / 8 rows), the datagram payload 8,896 against the run's 8,192."""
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
print('integer kernel by node:', sorted({n.get('int_kernel') for n in nodes}, key=str))
names = [s['name'] for s in nodes[0]['scenarios']]
by = {s: [next(x for x in n['scenarios'] if x['name'] == s) for n in nodes] for s in names}
table = {}
print('\n%-22s %-8s %4s %-4s %6s %6s %5s | %8s %8s %8s | %6s %5s' % ('scenario', 'kernel', 'rows', 'rec', 'dgram', 'passes', 'busy', 'pass ms', 'compute', 'exchange', 'misses', 'agree'))
for s in names:
    runs = by[s]
    if runs[0].get('ping'):
        applied = runs[0].get('busy_poll')
        print('%-22s (ping) busy poll %s' % (s, ('applied on %d of %d nodes' % (sum(1 for r in runs if r['busy_poll'] and r['busy_poll']['applied']), len(runs))) if applied else 'off'))
        continue
    force = runs[0].get('force')
    rows = force['rows'] if force else 1
    agree = all(r['tokens'] == runs[0]['tokens'] for r in runs)
    w, c, e, count = [], [], [], 0
    for r in runs:
        det = [p for p in r['pass_detail'] if p[0] == rows]
        count = len(det)
        if det:
            w.append(statistics.mean(p[1] for p in det)); c.append(statistics.mean(p[2] for p in det)); e.append(statistics.mean(p[3] for p in det))
    wall, comp, exch = (statistics.mean(x) if x else float('nan') for x in (w, c, e))
    busy = runs[0].get('busy_poll')
    busy_text = '-' if not busy else ('%d%s' % (busy['micros'], '' if busy['applied'] else '!'))
    table[s] = dict(rows=rows, rec=(force['record'] if force else None), wall=wall, comp=comp, exch=exch, runs=runs)
    print('%-22s %-8s %4d %-4s %6s %6d %5s | %8.1f %8.1f %8.1f | %6d %5s' % (s, runs[0].get('kernel', '?'), rows, ('yes' if force['record'] else 'no') if force else '-', runs[0].get('datagram'), count, busy_text, wall, comp, exch,
                                                                           sum(r.get('oracle_misses', 0) for r in runs), 'yes' if agree else 'NO'))
print('\nthe exchange step alone (microseconds a swap, median over nodes of each node\'s p10 / p50 / p90; both sides send and receive at once):')
for s in names:
    runs = by[s]
    if not runs[0].get('ping'):
        continue
    print('  %s' % s)
    for entry in runs[0]['ping']:
        key = (entry['distance'], entry['bytes'])
        vals = [next(p for p in r['ping'] if (p['distance'], p['bytes']) == key) for r in runs]
        print('    partner at distance %2d, %6d bytes: p10 %6.1f  p50 %6.1f  p90 %6.1f  mean %6.1f' % (key[0], key[1], statistics.median(v['p10_us'] for v in vals), statistics.median(v['p50_us'] for v in vals),
                                                                                                   statistics.median(v['p90_us'] for v in vals), statistics.median(v['mean_us'] for v in vals)))
print('\nbusy polling, off -> on (pass ms, exchange ms):')
for rows in (1, 4):
    a, b = table.get('rows-r%d-busy0' % rows), table.get('rows-r%d-busy50' % rows)
    if a and b:
        print('  rows %d: %.1f / %.1f -> %.1f / %.1f' % (rows, a['wall'], a['exch'], b['wall'], b['exch']))
for off, on in (('rows-r1-busy0-again', 'rows-r1-busy50-again'),):
    a, b = table.get(off), table.get(on)
    if a and b:
        print('  rows 1 again: %.1f / %.1f -> %.1f / %.1f' % (a['wall'], a['exch'], b['wall'], b['exch']))
print('\nwhat keeping the Mamba-2 states costs, in this run, the two ways (pass ms: no states / the old copy a row / the new one copy and replay; PERF-218 saw +7.5 / +10.1 / +19.5 with the old way):')
for rows in (2, 4, 8):
    a, c, b = table.get('rows-r%d' % rows), table.get('rows-r%d-rec-copy' % rows), table.get('rows-r%d-rec' % rows)
    if a and b and c:
        print('  rows %d: %.1f / %.1f (+%.1f, compute +%.1f) / %.1f (+%.1f, compute +%.1f)' % (rows, a['wall'], c['wall'], c['wall'] - a['wall'], c['comp'] - a['comp'], b['wall'], b['wall'] - a['wall'], b['comp'] - a['comp']))
print('\nboth levers on together (states kept the new way and busy polling 50) against the new way alone (pass ms / exchange ms):')
for rows in (4, 8):
    a, b = table.get('rows-r%d-rec' % rows), table.get('rows-r%d-rec-busy50' % rows)
    if a and b:
        print('  rows %d: %.1f / %.1f -> %.1f / %.1f' % (rows, a['wall'], a['exch'], b['wall'], b['exch']))
print('\nthe datagram payload 8,896 against 8,192 (pass ms, exchange ms):')
for rows in (4, 8):
    a, b = table.get('rows-r%d' % rows), table.get('dgram-8896-r%d' % rows)
    if a and b:
        print('  rows %d: 8192 %.1f / %.1f   8896 %.1f / %.1f' % (rows, a['wall'], a['exch'], b['wall'], b['exch']))
print('\nretransmitted datagrams (cumulative counters of all links) at the end of the first and the last scenario:', sum(l['retransmitted'] for r in by[names[0]] for l in r['links']), sum(l['retransmitted'] for r in by[names[-1]] for l in r['links']))
