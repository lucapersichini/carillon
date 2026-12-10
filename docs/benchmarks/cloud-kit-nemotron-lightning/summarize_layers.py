"""Summarises the LAYERS experiment on the 16-node ring (PERF-230, layers.py): python summarize_layers.py RESULTS_DIR [NAME]   (the folder with ring-<NAME>-<node>.json of every node).
Scenarios are named `<prompt>-<plain|mtpN>-<ahead|before>-<1|2>` (the router of the next layer of experts read during the exchange, or not; run in the order A B B A). Per scenario: whether the nodes agree on the tokens, whether they
are the tokens of the cell's first scenario (the change must move no token), tokens a second, the pass in ms, the compute by kind of layer (Mamba-2, experts, attention) and the head, the exchange, the datagrams sent again,
and the time of the phases of a layer of experts (the median over the nodes of each node's mean, microseconds); per cell the mean of the two runs of each arm against the other, with the two runs of each apart (the noise to
compare the change with), and the experts' layers by their place in the pass."""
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
tokens = {s: by[s][0]['tokens'] for s in done}


def mean(runs, f):
    return statistics.mean(f(r) for r in runs)


def phase(runs, key):
    return statistics.median(r['moe_phases_us']['phases'][key] for r in runs)


PHASES = ('norm', 'router', 'select', 'quantise', 'shared', 'routed')
print('\n%-26s %5s %6s %7s %8s | %6s %6s %6s %6s %6s | %5s' % ('scenario', 'agree', 'same=', 'tok/s', 'pass ms', 'mamba', 'experts', 'attn', 'head', 'exch', 'retr%'))
cells = {}
for s in done:
    runs = by[s]
    prompt, kind, arm, rep = s.split('-')
    agree = all(r['tokens'] == runs[0]['tokens'] for r in runs)
    first = next(x for x in done if x.startswith('%s-%s-' % (prompt, kind)))
    same = 'ref' if s == first else ('yes' if tokens[s] == tokens[first] else 'NO')
    row = dict(
        tps=mean(runs, lambda r: r['tokens_per_second']), pass_ms=mean(runs, lambda r: r['decode_ms']['mean']),
        mamba=mean(runs, lambda r: r['per_pass_ms']['mamba']['compute']), experts=mean(runs, lambda r: r['per_pass_ms']['moe']['compute']),
        attn=mean(runs, lambda r: r['per_pass_ms']['attention']['compute']), head=mean(runs, lambda r: r['per_pass_ms']['head']),
        exch=mean(runs, lambda r: r['per_pass_ms']['exchange_mean']),
        retr=100 * mean(runs, lambda r: r['links_delta']['retransmitted']) / max(mean(runs, lambda r: r['links_delta']['sent']), 1),
        phases={k: phase(runs, k) for k in PHASES} if all('moe_phases_us' in r for r in runs) else {}, name=s)
    print('%-26s %5s %6s %7.1f %8.1f | %6.2f %6.2f %6.2f %6.2f %6.1f | %5.2f' % (s, 'yes' if agree else 'NO', same, row['tps'], row['pass_ms'], row['mamba'], row['experts'], row['attn'], row['head'], row['exch'], row['retr']))
    cells.setdefault((prompt, kind), {}).setdefault(arm, []).append(row)

print('\nthe phases of a layer of experts, microseconds (median over the nodes of each node\'s mean): ' + ', '.join(PHASES))
for s in done:
    runs = by[s]
    if all('moe_phases_us' in r for r in runs):
        print('  %-26s %s   (%d layers timed a node)' % (s, '  '.join('%7.1f' % phase(runs, k) for k in PHASES), runs[0]['moe_phases_us']['layers']))

print('\nper cell, the mean of the two runs of each arm (ahead / before): pass ms, the experts\' compute ms a pass, tokens a second; the change of `ahead` against `before`')
for (prompt, kind), arms in cells.items():
    if 'ahead' in arms and 'before' in arms:
        m = lambda arm, key: statistics.mean(c[key] for c in arms[arm])
        print('  %-8s %-6s  ahead %5.1f / %5.2f / %5.1f   before %5.1f / %5.2f / %5.1f   (pass %+.2f ms, experts %+.2f ms = %+.1f us a layer, tokens a second %+.1f%%)' % (
            prompt, kind, m('ahead', 'pass_ms'), m('ahead', 'experts'), m('ahead', 'tps'), m('before', 'pass_ms'), m('before', 'experts'), m('before', 'tps'),
            m('ahead', 'pass_ms') - m('before', 'pass_ms'), m('ahead', 'experts') - m('before', 'experts'), 1000 * (m('ahead', 'experts') - m('before', 'experts')) / 23, 100 * (m('ahead', 'tps') / m('before', 'tps') - 1)))
print('\nthe spread inside a pair (the two runs of the same arm) is the noise to compare the change with.')
for (prompt, kind), arms in cells.items():
    for arm, cs in arms.items():
        if len(cs) == 2:
            print('  %-8s %-6s %-7s pass %5.1f and %5.1f ms   experts %5.2f and %5.2f ms   exchange %5.1f and %5.1f ms' % (prompt, kind, arm, cs[0]['pass_ms'], cs[1]['pass_ms'], cs[0]['experts'], cs[1]['experts'], cs[0]['exch'], cs[1]['exch']))

print('\nthe experts\' layers (microseconds, the median over the nodes of each node\'s mean) by place in the pass, the first run of each arm of the first cell')
first_cell = next(iter(cells))
for arm in ('ahead', 'before'):
    if arm in cells[first_cell]:
        s = cells[first_cell][arm][0]['name']
        layers = [[x[1] for x in r['per_layer_us'] if True] for r in by[s]]
        letters = [x[0] for x in by[s][0]['per_layer_us']]
        per = [statistics.median(layer[i] for layer in layers) for i in range(len(letters))]
        e = [p for p, l in zip(per, letters) if l == 'E']
        print('  %-26s experts %s   (mean %.0f)' % (s, ' '.join('%.0f' % x for x in e), statistics.mean(e)))
