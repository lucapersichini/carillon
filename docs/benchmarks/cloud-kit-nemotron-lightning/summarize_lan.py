"""Summarises the 1 Gbit/s LAN experiment (PERF-234, lan.py): python summarize_lan.py RESULTS_DIR [NAME]. Per configuration: the step alone (the median over the nodes of each node's median, microseconds, by message size, the two runs
of each in the order of the experiment), the passes (tokens a second, the pass, the compute and the exchange of a pass, the datagrams sent again) and whether the tokens are the same as the control's."""
import json
import statistics
import sys
from pathlib import Path

d = Path(sys.argv[1])
name = sys.argv[2] if len(sys.argv) > 2 else 'nano-ring-1'
files = sorted(d.glob('ring-%s-*.json' % name), key=lambda p: int(p.stem.rsplit('-', 1)[1]))
nodes = [json.loads(f.read_text()) for f in files]
print('nodes with a result:', len(nodes), 'of', nodes[0]['nodes'] if nodes else '?')
if not nodes:
    sys.exit(1)
if any(n.get('partial') for n in nodes):
    print('WARNING: partial results (the run ended before its last scenario)')
done = [s['name'] for s in nodes[0]['scenarios'] if all(any(x['name'] == s['name'] for x in n['scenarios']) for n in nodes)]
by = {s: [next(x for x in n['scenarios'] if x['name'] == s) for n in nodes] for s in done}
configs = []
for s in done:
    cfg = s.split('-')[1]
    if cfg not in configs:
        configs.append(cfg)


def runs_of(kind, cfg):
    return [s for s in done if s.startswith(kind + '-' + cfg + '-')]


print('\nthe step alone, microseconds: a swap of a message of the size shown with the partner at index distance 1 and 8 (median over the nodes of each node\'s p50; the runs of the configuration in the order of the experiment)')
print('%-7s %-28s | %s' % ('config', 'card', ' | '.join('%6d bytes d1 / d8' % b for b in (2688, 5376, 10752))))
for cfg in configs:
    cells = []
    for size in (2688, 5376, 10752):
        per = []
        for distance in (1, 8):
            vals = []
            for s in runs_of('ping', cfg):
                v = [next((p['p50_us'] for p in r['ping'] if p.get('distance') == distance and p['bytes'] == size), None) for r in by[s]]
                v = [x for x in v if x is not None]
                if v:
                    vals.append(statistics.median(v))
            per.append(' and '.join('%.0f' % x for x in vals) if vals else '-')
        cells.append('%s / %s' % (per[0], per[1]))
    link = by[runs_of('ping', cfg)[0]][0]['link'] if runs_of('ping', cfg) else {}
    print('%-7s %-28s | %s' % (cfg, '%s Mbit/s mtu %s switch %s' % (link.get('mbps'), link.get('mtu'), link.get('switch')), ' | '.join('%22s' % c for c in cells)))

print('\nthe tokens of the passes: the nodes must agree, and every configuration must give the tokens of the first one of its prompt (the card changes no token)')
passes = [s for s in done if not s.startswith('ping')]
for s in passes:
    runs = by[s]
    agree = all(r['tokens'] == runs[0]['tokens'] for r in runs)
    reference = next(x for x in passes if x.split('-')[0] == s.split('-')[0])
    print('%-18s %5s %6s' % (s, 'yes' if agree else 'NO', 'ref' if s == reference else ('yes' if runs[0]['tokens'] == by[reference][0]['tokens'] else 'NO')))

print('\nthe passes (mean over the nodes): tokens a second, the pass, the exchange and the compute of a pass, ms; the datagrams sent again over those sent (all links of a node)')
for s in passes:
    runs = by[s]
    sent = statistics.mean(r['links_delta']['sent'] for r in runs)
    again = statistics.mean(r['links_delta']['retransmitted'] for r in runs)
    print('  %-18s %5.1f tok/s  pass %6.1f  exchange %6.1f  compute %6.1f   sent again %6.1f of %7.1f' % (
        s, statistics.mean(r['tokens_per_second'] for r in runs), statistics.mean(r['decode_ms']['mean'] for r in runs), statistics.mean(r['per_pass_ms']['exchange_mean'] for r in runs),
        statistics.mean(r['per_pass_ms']['compute_mean'] for r in runs), again, sent))

print('\nthe swaps of the passes by their place in the butterfly (one row, 2,688 values): the median of the nodes\' p50, microseconds, step 0 to 3')
for s in passes:
    cells = []
    for step in range(4):
        v = []
        for r in by[s]:
            for e in r.get('exchange_steps', []):
                if e['step'] == step and e['values'] == 2688:
                    v.append(e['p50_us'])
        cells.append('%6.0f' % statistics.median(v) if v else '     -')
    print('  %-18s %s' % (s, ' '.join(cells)))
