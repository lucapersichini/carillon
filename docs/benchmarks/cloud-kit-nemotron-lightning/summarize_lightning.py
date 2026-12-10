"""Summarises the 16-node ring run of Nemotron 3.5 Lightning with its draft layer: python summarize_lightning.py RESULTS_DIR [NAME]   (the folder with ring-<NAME>-<node>.json of every node).
Per scenario: whether the nodes agree on the tokens, whether the drafts left the tokens of the plain scenario of the same prompt unchanged, the tokens a second (decode only, every pass timed whole: the verification and the drafting after it),
the tokens a pass, how often the draft at each position of the chain was right (given that the ones before it were), the ms of the verification and of the drafting. Then the best configuration per prompt and what 70 tokens a second asks for."""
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


def chain_chances(runs):
    """P(draft k right | the drafts before it right), from the passes of node 0: detail rows are [verification ms, drafting ms, drafts carried, accepted]."""
    rows = runs[0]['mtp']['detail']
    out = []
    for k in range(1, max((r[2] for r in rows), default=0) + 1):
        carried = [r for r in rows if r[2] >= k and r[3] >= k - 1]
        out.append(sum(r[3] >= k for r in carried) / len(carried) if carried else 0.)
    return out


print('\n%-26s %5s %6s %8s %8s %8s | %-20s | %8s %8s %8s' % ('scenario', 'agree', 'plain=', 'tok/s', 'tok/pass', 'pass ms', 'chance of draft 1..4', 'verif ms', 'draft ms', 'retrans'))
best = {}
for s in scenarios:
    runs = by[s]
    agree = all(r['tokens'] == runs[0]['tokens'] for r in runs)
    prompt = s.split('-')[0]
    integer = '-base-' in s
    reference = prompt + ('-base-f16' if integer else '-bf16-f32')
    same = 'ref' if reference == s else ('yes' if reference in tokens and tokens[s] == tokens[reference] else 'NO')
    tps = statistics.mean(r['tokens_per_second'] for r in runs)
    tpp = statistics.mean(r['speculation']['tokens_per_pass'] for r in runs)
    mean_ms = statistics.mean(r['decode_ms']['mean'] for r in runs)
    mtp = runs[0].get('mtp')
    chances = ' '.join('%.2f' % c for c in chain_chances(runs)) if mtp else ''
    verification = statistics.mean(r['mtp']['verification_ms_mean'] for r in runs) if mtp else 0.
    drafting = statistics.mean(r['mtp']['draft_ms_mean'] for r in runs) if mtp else 0.
    retrans = sum(link['retransmitted'] for r in runs for link in r['links'])
    print('%-26s %5s %6s %8.1f %8.2f %8.1f | %-20s | %8.1f %8.1f %8d' % (s, 'yes' if agree else 'NO', same, tps, tpp, mean_ms, chances, verification, drafting, retrans))
    if integer and 'again' not in s:
        best.setdefault(prompt, []).append((tps, s))
print('\nthe integer stack (the product), tokens a second by prompt: plain, and the best with the draft layer')
for prompt, rows in best.items():
    plain = next((t for t, s in rows if '-mtp' not in s), 0.)
    top = max(rows)
    print('  %-10s plain %5.1f   best %5.1f (%s)   x%.2f' % (prompt, plain, top[0], top[1], top[0] / plain if plain else 0))
print('\n70 tokens a second = 14.3 ms a token: with a pass of P ms carrying the drafts and drafting of D ms, the tokens a pass must reach (P + D) / 14.3.')
