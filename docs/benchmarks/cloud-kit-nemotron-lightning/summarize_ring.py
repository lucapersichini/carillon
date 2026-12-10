"""Summarises the results of the ring of the real model: python summarize_ring.py RESULTS_DIR [NAME]   (the folder with ring-<NAME>-<node>.json of every node; NAME defaults to the plan's).
For every scenario: whether the nodes agree on the tokens, the tokens a second (median and mean pass of the decode, the prompt as one pass apart), where a pass went (compute and exchange, by kind of layer), the spread of the nodes'
compute (the slowest node sets a layer's time), the retransmitted datagrams; and across the scenarios of one prompt how far the continuations agree (the FP16 wire's and the integer stack's effect on the real model's tokens)."""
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
print('share read s (min/max over nodes): %.0f / %.0f; integer stack s: %.0f / %.0f; waited for the ring s: %.0f / %.0f; resident MiB after the read: %.0f / %.0f' % (
    min(n['load_s'] for n in nodes), max(n['load_s'] for n in nodes), min(n['integer_stack_s'] for n in nodes), max(n['integer_stack_s'] for n in nodes),
    min(n['waited_for_ring_s'] for n in nodes), max(n['waited_for_ring_s'] for n in nodes), min(n['rss_mib_loaded'] for n in nodes), max(n['rss_mib_loaded'] for n in nodes)))
scenarios = [s['name'] for s in nodes[0]['scenarios']]
by = {s: [next(x for x in n['scenarios'] if x['name'] == s) for n in nodes] for s in scenarios}
tokens = {}
print('\n%-22s %5s %7s %9s %9s %8s %8s %8s | %7s %7s | moe c/x  mamba c/x  attn c/x  head argmax | retrans' % ('scenario', 'agree', 'prompt', 'prefill ms', 'pass ms', 'tok/s', 'tok/pass', 'accept', 'compute', 'exchg'))
for s in scenarios:
    runs = by[s]
    agree = all(r['tokens'] == runs[0]['tokens'] for r in runs)
    tokens[s] = runs[0]['tokens']
    p50 = statistics.mean(r['decode_ms']['p50'] for r in runs)
    tps = statistics.mean(r.get('tokens_per_second', r['tokens_per_second_mean']) for r in runs)
    tpp = statistics.mean(r.get('speculation', {}).get('tokens_per_pass', 1.) for r in runs)
    acc = statistics.mean(r.get('speculation', {}).get('acceptance', 0.) for r in runs)
    pp = lambda key, sub: statistics.mean((r['per_pass_ms'][key][sub] if sub else r['per_pass_ms'][key]) for r in runs)
    retrans = sum(l['retransmitted'] for r in runs for l in r['links'])
    print('%-22s %5s %7d %9.0f %9.1f %8.1f %8.2f %8.2f | %7.1f %7.1f | %4.1f/%-4.1f %4.1f/%-4.1f %4.1f/%-4.1f %5.2f %6.2f | %d' % (
        s, 'yes' if agree else 'NO', runs[0]['prompt_tokens'], statistics.mean(r['prefill_ms'] for r in runs), p50, tps, tpp, acc,
        pp('compute_mean', None), pp('exchange_mean', None), pp('moe', 'compute'), pp('moe', 'exchange'), pp('mamba', 'compute'), pp('mamba', 'exchange'), pp('attention', 'compute'),
        pp('attention', 'exchange'), pp('head', None), pp('argmax_exchange', None), retrans))
print('\ncompute spread across nodes (ms a pass, min / mean / max): the slowest node sets every layer\'s time')
for s in scenarios:
    c = [r['per_pass_ms']['compute_mean'] for r in by[s]]
    print('  %-22s %.1f / %.1f / %.1f' % (s, min(c), statistics.mean(c), max(c)))


def agreement(a, b):
    n = min(len(a), len(b)); same = sum(x == y for x, y in zip(a, b))
    first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), n)
    return same, n, first


print('\nguesses must not change a token: every scenario with guesses against the same prompt without them (both on the integer stack):')
for s_name in scenarios:
    if '-base-f16-d' in s_name:
        plain = s_name.rsplit('-d', 1)[0]
        if plain in tokens:
            print('  %-22s vs %-16s %s' % (s_name, plain, 'the same tokens' if tokens[s_name] == tokens[plain] else 'DIFFERENT TOKENS'))
print('\nagreement of the continuations (tokens the same, of the tokens, and the first token that differs):')
for prompt in sorted({s.split('-')[0] for s in scenarios}):
    ref = tokens.get(prompt + '-bf16-f32')
    for other in (prompt + '-bf16-f16', prompt + '-base-f16'):
        if ref is not None and other in tokens:
            same, n, first = agreement(ref, tokens[other])
            print('  %-22s vs %-16s %d / %d, first difference at token %s' % (other, 'bf16-f32', same, n, first if first < n else 'none'))
if len(sys.argv) > 3 and sys.argv[3] == '--text':
    sys.path.insert(0, '.local-lab/nemotron-lightning')
    import prompts
    tk = prompts.tokenizer()
    for s in scenarios:
        print('\n[%s] %s' % (s, tk.decode(tokens[s]).replace('\n', ' ')[:400]))
