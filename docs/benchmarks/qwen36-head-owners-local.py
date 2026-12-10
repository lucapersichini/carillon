"""PERF-333: the pause of the first drafted round after a read, four processes of qwen-ring-node on one PC over UDP with an emulated 1 Gbit/s card (4-bit wire): a prompt, then 24 tokens with three drafts forced
every round. The draft head's catch-up as before ("head_by_owners": false: the input matrix's parts summed over the ring, every node keeps every row's keys and values) and by owners (the default), each twice with
the order mirrored; with the attention split from 8,192 (the prompt below it) and from a quarter of the prompt (beyond it). Every node the same tokens, both ways of a place the same tokens.
Usage: python qwen36-head-owners-local.py PROGRAM MODEL_DIR OUT_DIR [PROMPT_TOKENS]
MODEL_DIR: a stand-in with a vocabulary of 4,096 and a draft head. The secret on the command line is a test value."""
import json, os, pathlib, random, subprocess, sys

program, model, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), pathlib.Path(sys.argv[3])
length = int(sys.argv[4]) if len(sys.argv) > 4 else 3000
out.mkdir(parents=True, exist_ok=True)
random.seed(33)
prompt = [random.randrange(4096) for _ in range(length)]
net = dict(wire='int4', datagram=1436, link={'mbps': 1000, 'mtu': 1500, 'switch': True}, drafts=3, round_parts=4)
ways = [('below-before', dict(head_by_owners=False)), ('below-owners', dict()), ('beyond-before', dict(head_by_owners=False, split_from=length // 4)), ('beyond-owners', dict(split_from=length // 4))]
scenarios = [dict(name='warm', prompt=prompt[:200], tokens=8)]
for order, chosen in enumerate((ways, ways[::-1])):
    scenarios += [dict(name='%s-%d' % (n, order), prompt=prompt, tokens=24, **net, **e) for n, e in chosen]
(out / 'scenarios.json').write_text(json.dumps(scenarios))
procs, logs = [], []
for me in range(4):
    log = open(out / ('node-%d.log' % me), 'w'); logs.append(log)
    procs.append(subprocess.Popen([program, '--model', model, '--nodes', '4', '--me', str(me), '--hosts', ','.join(['127.0.0.1'] * 4), '--bind', '127.0.0.1', '--base-port', '48980', '--secret', 'ab' * 32,
                                   '--no-placement', '--no-time-rounds', '--startup-secs', '240', '--threads', '1', '--scenarios', str(out / 'scenarios.json'), '--out', str(out / ('result-%d.json' % me))], stdout=log, stderr=subprocess.STDOUT))
try:
    ended = [p.wait(timeout=560) for p in procs]
except subprocess.TimeoutExpired:
    for p in procs:
        p.kill()
    raise
for log in logs:
    log.close()
if any(ended):
    print((out / 'node-0.log').read_text()[-3000:]); sys.exit(1)
results = [json.loads((out / ('result-%d.json' % me)).read_text())['scenarios'] for me in range(4)]
tokens = {}
for i, s in enumerate(scenarios[1:], 1):
    got = results[0][i]
    assert all(r[i]['tokens'] == got['tokens'] for r in results), (s['name'], 'the nodes disagree')
    tokens.setdefault(s['name'].split('-')[0], set()).add(tuple(got['tokens']))
    d, p = got['decode_ms'], got['per_pass_ms']
    print('%-16s first drafted round %6.0f ms (the head %6.0f ms in all) | other rounds %5.0f ms (middle) | prompt %5.1f s | slow waits %d'
          % (s['name'], d['max'], p['draft'] * got['decode_passes'], d['p50'], got['prefill_ms'] / 1e3, got['decode_slow_waits']['count']))
assert all(len(v) == 1 for v in tokens.values()), 'the ways of a place wrote other tokens'
print('ok: the same tokens both ways, below the split and beyond it')
