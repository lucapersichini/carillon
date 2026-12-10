"""PERF-364: what choosing a token by a draw costs a pass, against taking the likeliest, without drafts (so every pass
writes one token whatever is drawn). Four processes of qwen-ring-node on one PC over UDP with an emulated 1 Gbit/s card
(4-bit wire): a prompt, then 128 tokens, three ways, in six rounds of the three in a rotated order (the differences are
taken within each round, so that a slow stretch of the PC falls on all three):
    greedy  the likeliest token (the plain exchange of one pair a row)
    top     the whole draw (20 candidates a row through the exchange, the draw) at a temperature of 0.0001, which always
            falls on the likeliest token: the same tokens as greedy, so the difference is the choice's own cost
    drawn   the model card's thinking setting for coding (temperature 0.6, top-k 20, top-p 0.95): other tokens, so the
            difference adds what writing another text costs (on a random stand-in greedy tends to repeat itself)
Every node the same tokens; the same seed the same tokens; `top` the tokens of `greedy`.

Usage: python qwen36-sample-cost-local.py PROGRAM MODEL_DIR OUT_DIR
MODEL_DIR: a stand-in with the model's whole vocabulary (248,320), so that each node's share of the head is the real
one's at 4 nodes. The secret on the command line is a test value."""
import json, os, pathlib, random, statistics, subprocess, sys

program, model, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), pathlib.Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
random.seed(64)
prompt = [random.randrange(1000, 200000) for _ in range(256)]
net = dict(wire='int4', datagram=1436, link={'mbps': 1000, 'mtu': 1500, 'switch': True}, draft=False)
ways = [('greedy', dict()), ('top', dict(sample={'temperature': 0.0001, 'top_k': 20, 'top_p': 0.95, 'seed': 7})),
        ('drawn', dict(sample={'temperature': 0.6, 'top_k': 20, 'top_p': 0.95, 'seed': 7}))]
scenarios = [dict(name='warm', prompt=prompt[:64], tokens=8, **net)]
ROUNDS = 6
for order in range(ROUNDS):
    turn = order % 3
    for name, way in ways[turn:] + ways[:turn]:
        scenarios.append(dict(name='%s-%d' % (name, order), prompt=prompt, tokens=128, **net, **way))
(out / 'scenarios.json').write_text(json.dumps(scenarios))
procs, logs = [], []
for me in range(4):
    log = open(out / ('node-%d.log' % me), 'w'); logs.append(log)
    procs.append(subprocess.Popen([program, '--model', model, '--nodes', '4', '--me', str(me), '--hosts', ','.join(['127.0.0.1'] * 4), '--bind', '127.0.0.1', '--base-port', '48780', '--secret', 'ab' * 32,
                                   '--no-placement', '--no-time-rounds', '--startup-secs', '240', '--threads', '1', '--scenarios', str(out / 'scenarios.json'), '--out', str(out / ('result-%d.json' % me))], stdout=log, stderr=subprocess.STDOUT))
try:
    ended = [p.wait(timeout=900) for p in procs]
except subprocess.TimeoutExpired:
    for p in procs:
        p.kill()
    raise
for log in logs:
    log.close()
if any(ended):
    print((out / 'node-0.log').read_text()[-3000:]); sys.exit(1)
results = [json.loads((out / ('result-%d.json' % me)).read_text())['scenarios'] for me in range(4)]
passes, tokens = {}, {}
for i, s in enumerate(scenarios[1:], 1):
    got = results[0][i]
    assert all(r[i]['tokens'] == got['tokens'] for r in results), (s['name'], 'the nodes disagree')
    kind = s['name'].split('-')[0]
    tokens.setdefault(kind, set()).add(tuple(got['tokens']))
    passes.setdefault(kind, []).append(got['decode_ms']['p50'])
    print('%-9s a pass %6.2f ms (middle), %6.2f (mean) | %5.1f tokens a second | slow waits %d'
          % (s['name'], got['decode_ms']['p50'], got['decode_ms']['mean'], got['tokens_per_second'], got['decode_slow_waits']['count']))
assert all(len(v) == 1 for v in tokens.values()), 'the same way wrote other tokens'
assert tokens['top'] == tokens['greedy'], 'the draw at a tiny temperature did not fall on the likeliest token'
greedy_text, drawn_text = next(iter(tokens['greedy'])), next(iter(tokens['drawn']))
print('drawn tokens differ from the likeliest at %d of %d positions; distinct tokens: greedy %d, drawn %d'
      % (sum(a != b for a, b in zip(greedy_text, drawn_text)), len(greedy_text), len(set(greedy_text)), len(set(drawn_text))))
g = statistics.median(passes['greedy'])
for kind in ('top', 'drawn'):
    m = statistics.median(passes[kind])
    rounds = sorted(b - a for a, b in zip(passes['greedy'], passes[kind]))
    print('median of the middles: greedy %.2f ms, %s %.2f ms, difference %+.2f ms (%+.1f %%); within each round %s ms, their median %+.2f'
          % (g, kind, m, m - g, 100 * (m - g) / g, ' '.join('%+.2f' % d for d in rounds), statistics.median(rounds)))
(out / 'summary.json').write_text(json.dumps(dict(rounds=ROUNDS, tokens=128, passes_middle_ms=passes, scenarios=[s['name'] for s in scenarios[1:]]), indent=1))
