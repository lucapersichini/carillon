"""Summarises the REPEAT (make_repeat_scenarios.py): python summarize_repeat.py RESULTS_DIR [NAME]. For 4 rows (states kept) and one row: the pass of each scenario (mean over the nodes of each node's median pass of exactly that many rows, and the mean), the default (busy polling on) against off in
the order they ran, the mean of each, the pairs in which the default is faster, the spread of each mode."""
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
print('\n%-24s %4s | %8s %8s %8s %8s | %6s %5s' % ('scenario', 'rows', 'p50', 'mean', 'p90', 'exchange', 'misses', 'agree'))
for s in names:
    runs = [next(x for x in n['scenarios'] if x['name'] == s) for n in nodes]
    force = runs[0].get('force')
    rows = force['rows'] if force else 1
    meds, means, p90s, exch = [], [], [], []
    for r in runs:
        det = [p for p in r['pass_detail'] if p[0] == rows]
        w = sorted(p[1] for p in det)
        meds.append(statistics.median(w)); means.append(statistics.mean(w)); p90s.append(w[int((len(w) - 1) * 0.9)]); exch.append(statistics.mean(p[3] for p in det))
    res[s] = dict(rows=rows, p50=statistics.mean(meds), mean=statistics.mean(means), p90=statistics.mean(p90s), exch=statistics.mean(exch))
    print('%-24s %4d | %8.1f %8.1f %8.1f %8.1f | %6d %5s' % (s, rows, res[s]['p50'], res[s]['mean'], res[s]['p90'], res[s]['exch'], sum(r.get('oracle_misses', 0) for r in runs), 'yes' if all(r['tokens'] == runs[0]['tokens'] for r in runs) else 'NO'))
for tag, label in (('rows-r4-rec', '4 rows, states kept'), ('rows-r1', 'one row')):
    on = [res['%s-default-%d' % (tag, i)] for i in (1, 2, 3, 4)]
    off = [res['%s-off-%d' % (tag, i)] for i in (1, 2, 3, 4)]
    m_on, m_off = statistics.mean(x['mean'] for x in on), statistics.mean(x['mean'] for x in off)
    print('\n%s: default (on) %s   off %s' % (label, ' '.join('%.1f' % x['mean'] for x in on), ' '.join('%.1f' % x['mean'] for x in off)))
    print('  mean on %.2f ms (%.1f tokens a second)   mean off %.2f ms (%.1f tokens a second)   off - on = %.2f ms (%.1f percent); exchange on %.1f off %.1f' % (
        m_on, 1000 * (4 if tag == 'rows-r4-rec' else 1) / m_on, m_off, 1000 * (4 if tag == 'rows-r4-rec' else 1) / m_off, m_off - m_on, 100 * (m_off - m_on) / m_off,
        statistics.mean(x['exch'] for x in on), statistics.mean(x['exch'] for x in off)))
    print('  spread: on min %.1f max %.1f, off min %.1f max %.1f; in the order they ran (D O O D D O O D): %s' % (
        min(x['mean'] for x in on), max(x['mean'] for x in on), min(x['mean'] for x in off), max(x['mean'] for x in off),
        ' '.join(('D' if 'default' in s else 'O') + '%.1f' % res[s]['mean'] for s in names if s.startswith(tag))))
