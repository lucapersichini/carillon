"""Summarises the DATAGRAM experiment on the 16-node ring (PERF-229, datagram.py): python summarize_datagram.py RESULTS_DIR [NAME]   (the folder with ring-<NAME>-<node>.json of every node).
Pass scenarios are named `<prompt>-d<bytes>-<plain|mtpN>-<1|2>` (the payload of the datagrams a message is cut into, run in the order A B C C B A); the others are `ping-d<bytes>[-again]` (the exchange step alone, by
message size and partner). Per pass scenario: whether the nodes agree on the tokens, whether they are the tokens of the prompt's first plain scenario (the cut must change no token), tokens a second, tokens a pass, the pass in ms,
the compute and the exchange, the datagrams sent again; per cell the mean of the two runs of every payload against the control (8,192); the time of a swap by its place in the butterfly (the median over the nodes of each node's
mean); and the step alone as matrices of the median swap by message size and datagram payload."""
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


print('\n%-24s %5s %6s %7s %8s %8s | %6s %6s | %6s' % ('scenario', 'agree', 'plain=', 'tok/s', 'tok/pass', 'pass ms', 'comp', 'exch', 'retr%'))
cells = {}
for s in passes:
    runs = by[s]
    prompt, payload, kind, rep = s.split('-')
    agree = all(r['tokens'] == runs[0]['tokens'] for r in runs)
    reference = next((x for x in passes if x.startswith(prompt + '-') and x.split('-')[2] == 'plain'), None)
    same = 'ref' if s == reference else ('yes' if reference and tokens[s] == tokens[reference] else 'NO')
    tps = mean(runs, lambda r: r['tokens_per_second'])
    tpp = mean(runs, lambda r: r['speculation']['tokens_per_pass'])
    pass_ms = mean(runs, lambda r: r['decode_ms']['mean'])
    comp = mean(runs, lambda r: r['per_pass_ms']['compute_mean'])
    exch = mean(runs, lambda r: r['per_pass_ms']['exchange_mean'])
    sent = mean(runs, lambda r: r['links_delta']['sent'])
    retr = mean(runs, lambda r: r['links_delta']['retransmitted'])
    print('%-24s %5s %6s %7.1f %8.2f %8.1f | %6.1f %6.1f | %6.2f' % (s, 'yes' if agree else 'NO', same, tps, tpp, pass_ms, comp, exch, 100 * retr / max(sent, 1)))
    cells.setdefault((prompt, kind), {}).setdefault(payload, []).append(dict(tps=tps, pass_ms=pass_ms, exch=exch, comp=comp, name=s))

print('\nper cell, the mean of the two runs of each datagram payload: pass ms / exchange ms / tokens a second; the change against the control d8192')
for (prompt, kind), arms in cells.items():
    control = arms.get('d8192')
    text = '  %-8s %-6s' % (prompt, kind)
    for payload, cs in arms.items():
        m = lambda key: statistics.mean(c[key] for c in cs)
        text += '  %s %5.1f / %5.1f / %5.1f' % (payload, m('pass_ms'), m('exch'), m('tps'))
        if control and payload != 'd8192':
            c = lambda key: statistics.mean(x[key] for x in control)
            text += ' (%+.1f ms, %+.1f%%)' % (m('pass_ms') - c('pass_ms'), 100 * (m('tps') / c('tps') - 1))
    print(text)
print('\nthe spread inside a pair (the two runs of the same payload) is the noise to compare the change with.')
for (prompt, kind), arms in cells.items():
    for payload, cs in arms.items():
        if len(cs) == 2:
            print('  %-8s %-6s %-7s pass %5.1f and %5.1f ms   exchange %5.1f and %5.1f ms' % (prompt, kind, payload, cs[0]['pass_ms'], cs[1]['pass_ms'], cs[0]['exch'], cs[1]['exch']))

print('\nthe time of a swap by its place in the butterfly, microseconds (step 0 = the partner at index distance 1, right after the layer\'s compute; 1, 2, 3 = distance 2, 4, 8), the median over the nodes of each node\'s mean / p50 / p90')
for s in passes:
    if s.endswith('-1') and s.split('-')[1] in ('d8192', 'd2692', 'd5380', 'd6724'):
        runs = by[s]
        keys = sorted({(e['step'], e['values']) for r in runs for e in r.get('exchange_steps', [])})
        if not keys:
            continue
        print('  %s' % s)
        for step, values in keys:
            es = [e for r in runs for e in r['exchange_steps'] if (e['step'], e['values']) == (step, values)]
            print('      step %d  %6d values  swaps a node %5d   mean %6.1f  p50 %6.1f  p90 %6.1f' % (step, values, statistics.median(e['count'] for e in es), statistics.median(e['mean_us'] for e in es), statistics.median(e['p50_us'] for e in es), statistics.median(e['p90_us'] for e in es)))

print('\nthe exchange step alone (microseconds, the median over the nodes of each node\'s median of a swap, both sides sending at once): rows the message in bytes, columns the datagram payload')
matrix = {}
for s in pings:
    runs = by[s]
    payload = runs[0]['datagram']
    for entry in runs[0]['ping']:
        key = (entry['distance'], entry['bytes'])
        vals = [next(p for p in r['ping'] if (p['distance'], p['bytes']) == key) for r in runs]
        matrix.setdefault((entry['distance'], entry['bytes']), {})[s] = (payload, statistics.median(v['p50_us'] for v in vals), statistics.median(v['mean_us'] for v in vals))
order = [s for s in pings]
for distance in (1, 8):
    print('  partner at distance %d (p50 / mean)' % distance)
    print('    %8s ' % 'bytes' + ' '.join('%13s' % s.replace('ping-', '') for s in order))
    for size in sorted({k[1] for k in matrix}):
        cells_ = matrix.get((distance, size), {})
        print('    %8d ' % size + ' '.join(('%5.1f /%6.1f' % (cells_[s][1], cells_[s][2])) if s in cells_ else '%13s' % '-' for s in order))
