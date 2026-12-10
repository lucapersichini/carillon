"""Summarises the ROUTER experiment on the 16-node ring (PERF-227, router.py): python summarize_router.py RESULTS_DIR [NAME]   (the folder with ring-<NAME>-<node>.json of every node).
Scenario names are `<prompt>-<g|a>-<plain|mtpN>-<1|2>` (g: the generic router, a: the AVX2 one, run in the order g a a g). Per scenario: whether the nodes agree on the tokens, whether they are the tokens of the prompt's first
generic plain scenario (the router's bits must not depend on the loop), tokens a second, tokens a pass, the pass in ms, the compute and the exchange, the compute of the expert layers, the verification and the drafting.
Then, per prompt and depth, the mean of the two generic runs against the mean of the two AVX2 runs (the pass, the compute, the expert layers, tokens a second)."""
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
scenarios = [s['name'] for s in nodes[0]['scenarios']]
by = {s: [next(x for x in n['scenarios'] if x['name'] == s) for n in nodes] for s in scenarios}
tokens = {s: by[s][0]['tokens'] for s in scenarios}


def mean(runs, f):
    return statistics.mean(f(r) for r in runs)


print('\n%-22s %5s %6s %7s %8s %8s | %6s %6s | %6s | %6s %6s' % ('scenario', 'agree', 'plain=', 'tok/s', 'tok/pass', 'pass ms', 'comp', 'exch', 'moe', 'verif', 'draft'))
cells = {}
for s in scenarios:
    runs = by[s]
    prompt, variant, kind, rep = s.split('-')
    agree = all(r['tokens'] == runs[0]['tokens'] for r in runs)
    reference = '%s-g-plain-1' % prompt
    same = 'ref' if s == reference else ('yes' if reference in tokens and tokens[s] == tokens[reference] else 'NO')
    tps = mean(runs, lambda r: r['tokens_per_second'])
    tpp = mean(runs, lambda r: r['speculation']['tokens_per_pass'])
    pass_ms = mean(runs, lambda r: r['decode_ms']['mean'])
    comp = mean(runs, lambda r: r['per_pass_ms']['compute_mean'])
    exch = mean(runs, lambda r: r['per_pass_ms']['exchange_mean'])
    moe = mean(runs, lambda r: r['per_pass_ms']['moe']['compute'])
    mtp = runs[0].get('mtp')
    verification = mean(runs, lambda r: r['mtp']['verification_ms_mean']) if mtp else 0.
    drafting = mean(runs, lambda r: r['mtp']['draft_ms_mean']) if mtp else 0.
    print('%-22s %5s %6s %7.1f %8.2f %8.1f | %6.1f %6.1f | %6.1f | %6.1f %6.1f' % (s, 'yes' if agree else 'NO', same, tps, tpp, pass_ms, comp, exch, moe, verification, drafting))
    cells.setdefault((prompt, kind, variant), []).append(dict(tps=tps, pass_ms=pass_ms, comp=comp, moe=moe, verification=verification))
print('\nper prompt and depth, the mean of the two runs of each router (generic g / AVX2 a): the pass, the compute, the expert layers\' compute, tokens a second; and the change a against g')
for prompt, kind in dict.fromkeys((k[0], k[1]) for k in cells):
    g, a = cells.get((prompt, kind, 'g')), cells.get((prompt, kind, 'a'))
    if not g or not a:
        continue
    m = lambda cs, key: statistics.mean(c[key] for c in cs)
    print('  %-8s %-6s pass %5.1f / %5.1f ms (%+.1f)   compute %5.1f / %5.1f (%+.1f)   experts %5.1f / %5.1f (%+.1f)   %5.1f / %5.1f tok/s (%+.1f percent)' % (
        prompt, kind, m(g, 'pass_ms'), m(a, 'pass_ms'), m(a, 'pass_ms') - m(g, 'pass_ms'), m(g, 'comp'), m(a, 'comp'), m(a, 'comp') - m(g, 'comp'),
        m(g, 'moe'), m(a, 'moe'), m(a, 'moe') - m(g, 'moe'), m(g, 'tps'), m(a, 'tps'), 100 * (m(a, 'tps') / m(g, 'tps') - 1)))
print('\nthe spread inside a pair (the two runs of the same router) is the noise to compare the change with.')
for (prompt, kind, variant), cs in sorted(cells.items()):
    if len(cs) == 2:
        print('  %-8s %-6s %s pass %5.1f and %5.1f ms' % (prompt, kind, variant, cs[0]['pass_ms'], cs[1]['pass_ms']))
