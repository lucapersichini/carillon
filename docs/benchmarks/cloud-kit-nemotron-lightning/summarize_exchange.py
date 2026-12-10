"""Summarises the EXCHANGE experiment on the 16-node ring (PERF-228, exchange.py): python summarize_exchange.py RESULTS_DIR [NAME]   (the folder with ring-<NAME>-<node>.json of every node).
Pass scenarios are named `<prompt>-t<micros>-<plain|mtpN>-<1|2>` (the lowest timeout before a link retransmits, in microseconds, run in the order 300 1000 3000 3000 1000 300); the others are `ping-*` (the exchange step alone).
Per pass scenario: whether the nodes agree on the tokens, whether they are the tokens of the prompt's first plain scenario (the timeout must change no token), tokens a second, tokens a pass, the pass in ms, the compute and the exchange,
and what the links did (the mean of the nodes: the datagrams sent a pass, the share sent again, the copies received, the acknowledgements alone). Then, per cell, the mean of the two runs of every timeout against the 300 microseconds of the links.
Per step-alone scenario: the median over the nodes of each node's median (and 10th and 90th percentile) of a swap, by distance and size."""
import json
import statistics
import sys
from pathlib import Path

d = Path(sys.argv[1])
name = sys.argv[2] if len(sys.argv) > 2 else 'lightning-ring-1'
files = sorted(d.glob('ring-%s-*.json' % name), key=lambda p: int(p.stem.rsplit('-', 1)[1]))
nodes = [json.loads(f.read_text()) for f in files]
print('nodes with a result:', len(nodes), 'of', nodes[0]['nodes'] if nodes else '?')
if not nodes:
    sys.exit(1)
if any(n.get('partial') for n in nodes):
    print('WARNING: partial results (the run ended before its last scenario)')
done = [s['name'] for s in nodes[0]['scenarios'] if all(any(x['name'] == s['name'] for x in n['scenarios']) for n in nodes)]
by = {s: [next(x for x in n['scenarios'] if x['name'] == s) for n in nodes] for s in done}
passes = [s for s in done if not s.startswith('ping')]
pings = [s for s in done if s.startswith('ping')]
tokens = {s: by[s][0]['tokens'] for s in done}


def mean(runs, f):
    return statistics.mean(f(r) for r in runs)


print('\n%-24s %5s %6s %7s %8s %8s | %6s %6s | %7s %6s %6s %6s' % ('scenario', 'agree', 'plain=', 'tok/s', 'tok/pass', 'pass ms', 'comp', 'exch', 'sent/ps', 'retr%', 'dup/ps', 'ack/ps'))
cells = {}
for s in passes:
    runs = by[s]
    prompt, arm, kind, rep = s.split('-')
    agree = all(r['tokens'] == runs[0]['tokens'] for r in runs)
    reference = next((x for x in passes if x.startswith(prompt + '-') and x.split('-')[2] == 'plain'), None)
    same = 'ref' if s == reference else ('yes' if reference and tokens[s] == tokens[reference] else 'NO')
    tps = mean(runs, lambda r: r['tokens_per_second'])
    tpp = mean(runs, lambda r: r['speculation']['tokens_per_pass'])
    pass_ms = mean(runs, lambda r: r['decode_ms']['mean'])
    comp = mean(runs, lambda r: r['per_pass_ms']['compute_mean'])
    exch = mean(runs, lambda r: r['per_pass_ms']['exchange_mean'])
    n_passes = runs[0]['decode_passes'] + 1                                                       # the prompt's pass and the decode's
    sent = mean(runs, lambda r: r['links_delta']['sent'])
    retr = mean(runs, lambda r: r['links_delta']['retransmitted'])
    dup = mean(runs, lambda r: r['links_delta']['duplicates'])
    ack = mean(runs, lambda r: r['links_delta']['acks_alone'])
    print('%-24s %5s %6s %7.1f %8.2f %8.1f | %6.1f %6.1f | %7.0f %6.2f %6.1f %6.1f' % (s, 'yes' if agree else 'NO', same, tps, tpp, pass_ms, comp, exch, sent / n_passes, 100 * retr / max(sent, 1), dup / n_passes, ack / n_passes))
    cells.setdefault((prompt, kind, arm), []).append(dict(tps=tps, pass_ms=pass_ms, exch=exch, comp=comp, retr=100 * retr / max(sent, 1)))

print('\nper cell, the mean of the two runs of each timeout (microseconds): pass ms / exchange ms / retransmitted percent / tokens a second; the change of 1000 and 3000 against 300')
for prompt, kind in dict.fromkeys((k[0], k[1]) for k in cells):
    row = {arm: cells.get((prompt, kind, arm)) for arm in ('t300', 't1000', 't3000')}
    if not all(row.values()):
        continue
    m = lambda cs, key: statistics.mean(c[key] for c in cs)
    text = '  %-8s %-6s' % (prompt, kind)
    for arm, cs in row.items():
        text += '  %s %5.1f / %5.1f / %5.2f%% / %5.1f' % (arm, m(cs, 'pass_ms'), m(cs, 'exch'), m(cs, 'retr'), m(cs, 'tps'))
    base = row['t300']
    text += '   | pass %+.1f %+.1f ms, tokens a second %+.1f %+.1f percent' % (
        m(row['t1000'], 'pass_ms') - m(base, 'pass_ms'), m(row['t3000'], 'pass_ms') - m(base, 'pass_ms'),
        100 * (m(row['t1000'], 'tps') / m(base, 'tps') - 1), 100 * (m(row['t3000'], 'tps') / m(base, 'tps') - 1))
    print(text)
print('\nthe spread inside a pair (the two runs of the same timeout) is the noise to compare the change with.')
for (prompt, kind, arm), cs in sorted(cells.items()):
    if len(cs) == 2:
        print('  %-8s %-6s %-6s pass %5.1f and %5.1f ms   retransmitted %5.2f and %5.2f percent' % (prompt, kind, arm, cs[0]['pass_ms'], cs[1]['pass_ms'], cs[0]['retr'], cs[1]['retr']))

print('\nthe exchange step alone (microseconds, the median over the nodes of each node\'s p10 / p50 / p90 / mean of a swap, both sides sending at once)')
for s in pings:
    runs = by[s]
    fields = ('timeout %s us' % runs[0]['rto_min_us']) if runs[0].get('rto_min_us') else 'timeout 300 us'
    delta = runs[0]['links_delta']
    sent = mean(runs, lambda r: r['links_delta']['sent'])
    retr = mean(runs, lambda r: r['links_delta']['retransmitted'])
    print('%-18s datagram %s, %s, datagrams sent a node %.0f, sent again %.1f (%.3f percent)' % (s, runs[0]['datagram'], fields, sent, retr, 100 * retr / max(sent, 1)))
    for entry in runs[0]['ping']:
        key = (entry['distance'], entry['bytes'])
        vals = [next(p for p in r['ping'] if (p['distance'], p['bytes']) == key) for r in runs]
        print('    distance %2d  %6d bytes   p10 %5.1f  p50 %5.1f  p90 %5.1f  mean %5.1f' % (
            key[0], key[1], statistics.median(v['p10_us'] for v in vals), statistics.median(v['p50_us'] for v in vals),
            statistics.median(v['p90_us'] for v in vals), statistics.median(v['mean_us'] for v in vals)))
