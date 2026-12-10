"""Summarises the first-token experiment (lan_prefill.py): python summarize_prefill.py RESULTS_DIR [NAME]. Per configuration, the mean over its runs and the nodes: the prompt's time and tokens a second, its compute and exchange,
the datagrams the links sent for it and how many were sent again or acknowledged alone, and the decode's tokens a second after it; then whether every node and every pass gave the same tokens."""
import json
import statistics
import sys
from pathlib import Path

d = Path(sys.argv[1])
name = sys.argv[2] if len(sys.argv) > 2 else 'nano-ring-1'
nodes = [json.loads(f.read_text()) for f in sorted(d.glob('ring-%s-*.json' % name), key=lambda p: int(p.stem.rsplit('-', 1)[1]))]
print('nodes with a result:', len(nodes), 'of', nodes[0]['nodes'] if nodes else '?')
if not nodes:
    sys.exit(1)
if any(n.get('partial') for n in nodes):
    print('WARNING: partial results (the run ended before its last scenario)')
done = [s['name'] for s in nodes[0]['scenarios'] if all(any(x['name'] == s['name'] for x in n['scenarios']) for n in nodes)]
by = {s: [next(x for x in n['scenarios'] if x['name'] == s) for n in nodes] for s in done}
configs = list(dict.fromkeys(s.split('-')[1] for s in done))


def mean(runs, value):
    return statistics.mean(value(r) for s in runs for r in by[s])


print('\n%-6s %4s %6s | %9s %7s %8s %9s | %9s %9s %9s | %s' % ('config', 'runs', 'prompt', 'prompt ms', 'tok/s', 'compute', 'exchange', 'datagrams', 'again', 'acks only', 'decode tok/s (each run: prompt ms)'))
for cfg in configs:
    runs = [s for s in done if s.split('-')[1] == cfg]
    tokens = by[runs[0]][0]['prompt_tokens']
    ms = mean(runs, lambda r: r['prefill_ms'])
    print('%-6s %4d %6d | %9.0f %7.0f %8.0f %9.0f | %9.0f %9.0f %9.0f | %5.1f (%s)' % (
        cfg, len(runs), tokens, ms, tokens * 1000 / ms, mean(runs, lambda r: r['prefill_compute_ms']), mean(runs, lambda r: r['prefill_exchange_ms']),
        mean(runs, lambda r: r['prefill_links']['sent']), mean(runs, lambda r: r['prefill_links']['retransmitted']), mean(runs, lambda r: r['prefill_links']['acks_alone']),
        mean(runs, lambda r: r['tokens_per_second']), ', '.join('%.0f' % statistics.mean(r['prefill_ms'] for r in by[s]) for s in runs)))

first = by[done[0]][0]['tokens']
agree = all(r['tokens'] == by[s][0]['tokens'] for s in done for r in by[s])
same = all(by[s][0]['tokens'] == first for s in done)
print('\nevery node gives the same tokens:', 'yes' if agree else 'NO', '| every pass gives the tokens of the first:', 'yes' if same else 'NO')
