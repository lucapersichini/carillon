"""Summarises the 8-bit wire speed experiment (lan_wire.py): python summarize_wire8.py RESULTS_DIR [NAME]. Per configuration (card and wire): the step alone (the median over the nodes of each node's median, microseconds, by message
size, the two runs of each in the order of the experiment), the passes (tokens a second, the pass, the exchange and the compute of a pass, the datagrams sent again), whether the nodes agree on the tokens, whether a
configuration gives the tokens of the first one of its prompt AND WIRE (the card changes no token) and how far the 8-bit wire's tokens run with the FP16 wire's (another approximation: they may part)."""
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


SIZES = (2772, 5376)
print('\nthe step alone, microseconds: a swap of a message of the size shown with the partner at index distance 1 and 8 (median over the nodes of each node\'s p50; the runs of the configuration in the order of the experiment)')
print('%-6s %-34s | %s' % ('config', 'card', ' | '.join('%6d bytes d1 / d8' % b for b in SIZES)))
for cfg in configs:
    cells = []
    for size in SIZES:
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
    print('%-6s %-34s | %s' % (cfg, '%s Mbit/s mtu %s switch %s' % (link.get('mbps'), link.get('mtu'), link.get('switch')), ' | '.join('%22s' % c for c in cells)))


def prompt_of(s):
    return s.split('-')[0]


def wire_of(s):
    return by[s][0]['wire']


passes = [s for s in done if not s.startswith('ping')]
print('\nthe tokens of the passes: the nodes must agree; every configuration must give the tokens of the first one of its prompt and wire; "as FP16" is how many tokens of the continuation are those of the FP16 wire before the first that differs')
print('%-18s %-4s %-6s %-9s %s' % ('pass', 'wire', 'agree', 'as first', 'as FP16'))
for s in passes:
    runs = by[s]
    agree = all(r['tokens'] == runs[0]['tokens'] for r in runs)
    reference = next(x for x in passes if prompt_of(x) == prompt_of(s) and wire_of(x) == wire_of(s))
    same = 'ref' if s == reference else ('yes' if runs[0]['tokens'] == by[reference][0]['tokens'] else 'NO')
    other = next((x for x in passes if prompt_of(x) == prompt_of(s) and wire_of(x) == 'f16'), None)
    prefix = '-'
    if other is not None and wire_of(s) != 'f16':
        mine, theirs = runs[0]['tokens'], by[other][0]['tokens']
        k = next((i for i, (a, b) in enumerate(zip(mine, theirs)) if a != b), min(len(mine), len(theirs)))
        prefix = '%d of %d' % (k, len(mine))
    print('%-18s %-4s %-6s %-9s %s' % (s, wire_of(s), 'yes' if agree else 'NO', same, prefix))

print('\nthe passes (mean over the nodes): tokens a second, the pass, the exchange and the compute of a pass, ms; the datagrams sent again over those sent (all links of a node)')
for s in passes:
    runs = by[s]
    sent = statistics.mean(r['links_delta']['sent'] for r in runs)
    again = statistics.mean(r['links_delta']['retransmitted'] for r in runs)
    print('  %-18s %-4s %5.1f tok/s  pass %6.1f  exchange %6.1f  compute %6.1f   sent again %6.1f of %7.1f' % (
        s, wire_of(s), statistics.mean(r['tokens_per_second'] for r in runs), statistics.mean(r['decode_ms']['mean'] for r in runs), statistics.mean(r['per_pass_ms']['exchange_mean'] for r in runs),
        statistics.mean(r['per_pass_ms']['compute_mean'] for r in runs), again, sent))

print('\nthe configurations (mean of their chat passes): tokens a second and the exchange of a pass, ms')
for cfg in configs:
    mine = runs_of('chatsky', cfg)
    if mine:
        print('  %-6s %5.1f tok/s  exchange %6.1f ms  (%s)' % (cfg, statistics.mean(r['tokens_per_second'] for s in mine for r in by[s]), statistics.mean(r['per_pass_ms']['exchange_mean'] for s in mine for r in by[s]), ', '.join('%.1f' % statistics.mean(r['tokens_per_second'] for r in by[s]) for s in mine)))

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
