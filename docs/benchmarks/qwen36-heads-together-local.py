"""Four processes of qwen-ring-node on one PC with two compute threads each (PERF-342): users writing together with their draft heads a step at a time together, one after the other, and not drafting: the same
tokens on every node, a long text joining too, and with an attention split from a length the heads pass (where they draft one after the other by themselves; against a token each with the same split, as a split
attention sums in another order). Usage:
python qwen36-heads-together-local.py NODE_PROGRAM MODEL_DIR OUT_DIR"""
import json, os, pathlib, random, subprocess, sys

program, model, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), pathlib.Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
random.seed(5)
ids = lambda n: [random.randrange(4096) for _ in range(n)]
p1, p2, p3, long = ids(40), ids(37), ids(21), ids(150)
base = dict(wire='int4', stop=[])
ways = {'plain': dict(drafts_together=[0, 0]), 'drafts': dict(drafts_together=[2, 1]), 'forced': dict(drafts_together=[3, 2], drafts=3), 'inturn': dict(drafts_together=[3, 2], drafts=3, heads_together=False),
        'split': dict(drafts_together=[3, 2], drafts=3, split_from=24), 'splitplain': dict(drafts_together=[0, 0], split_from=24)}
scenarios = []
for users, others in ((2, [p2]), (3, [p2, p3])):
    for name, extra in ways.items():
        scenarios.append(dict(name='u%d-%s' % (users, name), prompt=p1, others=others, tokens=25, **base, **extra))
for name, extra in ways.items():
    scenarios.append(dict(name='join-%s' % name, prompt=p1, others=[p2], join=long, join_after=3, join_tokens=6, tokens=30, **base, **extra))
(out / 'scenarios.json').write_text(json.dumps(scenarios))
procs, logs = [], []
for me in range(4):
    log = open(out / ('node-%d.log' % me), 'w')
    logs.append(log)
    procs.append(subprocess.Popen([program, '--model', model, '--nodes', '4', '--me', str(me), '--hosts', ','.join(['127.0.0.1'] * 4), '--bind', '127.0.0.1', '--base-port', '48420', '--secret', 'ab' * 32,
                                   '--no-placement', '--startup-secs', '300', '--threads', '2', '--scenarios', str(out / 'scenarios.json'), '--out', str(out / ('result-%d.json' % me))], stdout=log, stderr=subprocess.STDOUT))
ended = [p.wait(timeout=900) for p in procs]
for log in logs:
    log.close()
if any(ended):
    print((out / 'node-0.log').read_text()[-3000:]); sys.exit(1)
results = [json.loads((out / ('result-%d.json' % me)).read_text()) for me in range(4)]
streams = {}
for i, s in enumerate(scenarios):
    got = results[0]['scenarios'][i]
    assert all(r['scenarios'][i]['streams'] == got['streams'] for r in results), (s['name'], 'the nodes disagree')
    streams[s['name']] = got['streams']
    extra = ''
    if 'tokens_a_pass' in got:
        assert got['heads_together'] == scenarios[i].get('heads_together', True)
        extra = 'tokens a pass %.2f, drafts verified %d taken %d' % (got['tokens_a_pass'], got.get('drafts_verified', 0), got.get('drafts_taken', 0))
    print('%-12s %s' % (s['name'], extra))
for group in ('u2', 'u3', 'join'):
    for way, against in (('drafts', 'plain'), ('forced', 'plain'), ('inturn', 'plain'), ('split', 'splitplain')):
        assert streams['%s-%s' % (group, way)] == streams['%s-%s' % (group, against)], (group, way, 'writes other tokens')
    print('%-5s split and whole attention the same tokens: %s' % (group, streams['%s-splitplain' % group] == streams['%s-plain' % group]))
print('ok: every node the same tokens, with and without drafts the same tokens')
