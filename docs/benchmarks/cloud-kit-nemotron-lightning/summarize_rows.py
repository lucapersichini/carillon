"""Summarises the ROWS experiment on the 16-node ring (PERF-226, rows.py): python summarize_rows.py RESULTS_DIR [NAME]   (the folder with ring-<NAME>-<node>.json of every node).
Scenario names are `<prompt>-<config>-<plain|mtpN>[-again]`; config a is the control (dense 2 threads, experts one after the other), b the experts of a layer on 2 threads, c dense 4 threads and the experts on 4 threads.
Per scenario: whether the nodes agree on the tokens, whether they are the tokens of the prompt's `a-plain` scenario (the bits must not depend on the threads or the drafts), tokens a second (decode only), tokens a pass, the pass in ms,
where it went (compute and exchange of the Mamba-2, attention and expert layers, the head), the verification and the drafting of the draft layer. Then, per prompt and depth, the three configs side by side and what 70 tokens a second asks for."""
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


def parts(s):
    prompt, config, kind = s.split('-')[:3]
    return prompt, config, kind


def mean(runs, f):
    return statistics.mean(f(r) for r in runs)


print('\n%-24s %5s %6s %7s %8s %8s | %6s %6s | %5s %5s %5s %5s %5s | %6s %6s %6s' % ('scenario', 'agree', 'plain=', 'tok/s', 'tok/pass', 'pass ms', 'comp', 'exch', 'mamba', 'attn', 'moe', 'head', 'embed', 'verif', 'draft', 'retx'))
table = {}
for s in scenarios:
    runs = by[s]
    agree = all(r['tokens'] == runs[0]['tokens'] for r in runs)
    prompt, config, kind = parts(s)
    reference = '%s-a-plain' % prompt
    same = 'ref' if s == reference else ('yes' if reference in tokens and tokens[s] == tokens[reference] else 'NO')
    tps = mean(runs, lambda r: r['tokens_per_second'])
    tpp = mean(runs, lambda r: r['speculation']['tokens_per_pass'])
    pass_ms = mean(runs, lambda r: r['decode_ms']['mean'])
    p = lambda r, k: r['per_pass_ms'][k]
    comp = mean(runs, lambda r: p(r, 'compute_mean'))
    exch = mean(runs, lambda r: p(r, 'exchange_mean'))
    kinds = {k: mean(runs, lambda r, k=k: p(r, k)['compute']) for k in ('mamba', 'attention', 'moe')}
    head = mean(runs, lambda r: p(r, 'head'))
    embed = mean(runs, lambda r: p(r, 'embed'))
    mtp = runs[0].get('mtp')
    verification = mean(runs, lambda r: r['mtp']['verification_ms_mean']) if mtp else 0.
    drafting = mean(runs, lambda r: r['mtp']['draft_ms_mean']) if mtp else 0.
    retx = sum(link['retransmitted'] for r in runs for link in r['links'])
    print('%-24s %5s %6s %7.1f %8.2f %8.1f | %6.1f %6.1f | %5.1f %5.1f %5.1f %5.1f %5.2f | %6.1f %6.1f %6d' % (s, 'yes' if agree else 'NO', same, tps, tpp, pass_ms, comp, exch, kinds['mamba'], kinds['attention'], kinds['moe'], head, embed, verification, drafting, retx))
    if 'again' not in s:
        table[(prompt, kind, config)] = dict(tps=tps, tpp=tpp, pass_ms=pass_ms, verification=verification, drafting=drafting, comp=comp, exch=exch, moe=kinds['moe'], mamba=kinds['mamba'])
print('\nper prompt and depth: tokens a second with the settings a (control) / b (experts on 2) / c (dense 4, experts on 4), and the pass in ms')
for prompt in dict.fromkeys(parts(s)[0] for s in scenarios):
    for kind in ('plain', 'mtp1', 'mtp2', 'mtp4'):
        cells = [table.get((prompt, kind, c)) for c in 'abc']
        if not any(cells):
            continue
        print('  %-8s %-6s ' % (prompt, kind) + '   '.join('%s %5.1f tok/s (pass %5.1f ms, x%.2f)' % (c, x['tps'], x['pass_ms'], x['tps'] / cells[0]['tps']) if x and cells[0] else '%s      -' % c for c, x in zip('abc', cells)))
print('\n70 tokens a second = 14.3 ms a token: a pass of P ms (the verification and the drafting after it) at T tokens a pass reaches it when P / T <= 14.3.')
