"""Summarises the FAN-OUT experiment (PERF-233, fan.py): python summarize_fan.py RESULTS_DIR [NAME]. Per fan size (1 to 4 partners at once) and message size: the median over the nodes of each node's median, mean and p90 of the
microseconds a round took; the cost of each extra message in the round (the slope over the fan sizes), and the round of 15 messages and the butterfly's four steps it would replace, DERIVED by extending the line (the
ring has 4 links: nothing measured beyond 4). Then the passes: the pass and the phases of a Mamba-2 layer and of a layer of experts with the real weights."""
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
pings = [s for s in done if s.startswith('ping')]
cells = {}
for s in pings:
    for entry in by[s][0]['ping']:
        key = (entry['fan'], entry['bytes'])
        vals = [next(p for p in r['ping'] if (p['fan'], p['bytes']) == key) for r in by[s]]
        cells.setdefault(key, []).append(dict(name=s, p50=statistics.median(v['p50_us'] for v in vals), mean=statistics.median(v['mean_us'] for v in vals), p90=statistics.median(v['p90_us'] for v in vals)))
print('\nthe round with `fan` partners at once, microseconds (median over the nodes; the two runs of each, in the order of the experiment)')
print('%8s %6s | %s' % ('bytes', 'fan', 'p50 of the runs | mean, p90'))
for size in sorted({k[1] for k in cells}):
    for fan in sorted({k[0] for k in cells}):
        runs = cells.get((fan, size), [])
        if runs:
            print('%8d %6d | %s | mean %6.1f p90 %6.1f' % (size, fan, ' and '.join('%6.1f' % r['p50'] for r in runs), statistics.mean(r['mean'] for r in runs), statistics.mean(r['p90'] for r in runs)))
print('\nthe cost of each extra message in the round (a line through the p50 of fan 1 to 4, the mean of the runs), and what it implies')
for size in sorted({k[1] for k in cells}):
    xs = sorted(f for f, s in cells if s == size)
    ys = [statistics.mean(r['p50'] for r in cells[(f, size)]) for f in xs]
    if len(xs) >= 2:
        mx, my = statistics.mean(xs), statistics.mean(ys)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        intercept = my - slope * mx
        one = ys[0]
        print('  %6d bytes: a round of 1 = %.1f us, each extra message +%.1f us; a round of 15 would be %.1f us (derived) against 4 butterfly steps of %.1f = %.1f us' % (size, one, slope, intercept + slope * 15, one, 4 * one))
passes = [x for x in done if not x.startswith('ping')]
print('\nthe tokens of the passes (the nodes must agree and the drafts change no token): scenario, nodes agree, same tokens as the first plain pass of its prompt')
for s_ in passes:
    runs = by[s_]
    agree = all(r['tokens'] == runs[0]['tokens'] for r in runs)
    reference = next((x for x in passes if x.split('-')[0] == s_.split('-')[0] and x.split('-')[1] == 'plain'), None)
    same = 'ref' if s_ == reference else ('yes' if reference and by[s_][0]['tokens'] == by[reference][0]['tokens'] else 'NO')
    print('%-20s %5s %6s' % (s_, 'yes' if agree else 'NO', same))
print('\nthe passes')
for s in [x for x in done if not x.startswith('ping')]:
    runs = by[s]
    print('  %-20s tokens a second %5.1f  pass %5.1f ms  | Mamba-2 compute %5.2f ms  experts %5.2f ms  attention %5.2f ms  head %4.2f  exchange %5.1f' % (
        s, statistics.mean(r['tokens_per_second'] for r in runs), statistics.mean(r['decode_ms']['mean'] for r in runs), statistics.mean(r['per_pass_ms']['mamba']['compute'] for r in runs),
        statistics.mean(r['per_pass_ms']['moe']['compute'] for r in runs), statistics.mean(r['per_pass_ms']['attention']['compute'] for r in runs), statistics.mean(r['per_pass_ms']['head'] for r in runs),
        statistics.mean(r['per_pass_ms']['exchange_mean'] for r in runs)))
    if all('mamba_phases_us' in r for r in runs):
        keys = list(runs[0]['mamba_phases_us']['phases'])
        print('      a Mamba-2 layer, us: ' + ', '.join('%s %.1f' % (k, statistics.median(r['mamba_phases_us']['phases'][k] for r in runs)) for k in keys) + '   (%d layers timed a node)' % runs[0]['mamba_phases_us']['layers'])
    if all('moe_phases_us' in r for r in runs):
        keys = list(runs[0]['moe_phases_us']['phases'])
        print('      a layer of experts, us: ' + ', '.join('%s %.1f' % (k, statistics.median(r['moe_phases_us']['phases'][k] for r in runs)) for k in keys))
