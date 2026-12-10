"""Four processes of qwen-ring-node on one PC with two compute threads each (PERF-343): one user writing with drafts copied from the sequence, a long text joining a writer served as a turn, a split attention; every
node and every way the same tokens. Then copies where the links take fewer rows without an acknowledgement (datagrams of 8,192 bytes with a window of 8; the exact wire) or sums in flight are off
("overlap": false): shorter rounds, the same tokens. Then rounds of 7 and of 15 drafts taken from the known continuation (every draft right), over the same network code: the same tokens. Since PERF-345 copies are on unless said: the reference ("plain") says
"copy_drafts": false, a way that says nothing ("default") must run as 6 matching and 7 copied, and the program's --no-copy-drafts must turn them off (what the
default copies, on a prompt made for it: the engine test a_node_copies_unless_told_not_to; the stand-in here may write nothing that 6 tokens agree on). Usage:
python qwen36-copy-drafts-local.py NODE_PROGRAM MODEL_DIR OUT_DIR"""
import json, os, pathlib, random, subprocess, sys

program, model, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), pathlib.Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
random.seed(7)
ids = lambda n: [random.randrange(4096) for _ in range(n)]
a, b, long = ids(30), ids(12), ids(150)
# a prompt that says parts of itself again: something to copy at once
prompt = a + b + a[:18] + b[:6] + a[:9]
base = dict(wire='int4', stop=[], tokens=60)
copies = {'plain': dict(copy_drafts=False), 'default': {}, 'copy1x15': dict(copy_drafts=[1, 15]), 'copy1x3': dict(copy_drafts=[1, 3]), 'copy2x7': dict(copy_drafts=[2, 7]), 'copy6x7': dict(copy_drafts=[6, 7])}


def run(scenarios, tag, port, *flags):
    (out / (tag + '.json')).write_text(json.dumps(scenarios))
    procs, logs = [], []
    for me in range(4):
        log = open(out / ('%s-node-%d.log' % (tag, me)), 'w')
        logs.append(log)
        procs.append(subprocess.Popen([program, '--model', model, '--nodes', '4', '--me', str(me), '--hosts', ','.join(['127.0.0.1'] * 4), '--bind', '127.0.0.1', '--base-port', str(port), '--secret', 'cd' * 32,
                                       '--no-placement', '--startup-secs', '300', '--threads', '2', *flags, '--scenarios', str(out / (tag + '.json')), '--out', str(out / ('%s-result-%d.json' % (tag, me)))], stdout=log, stderr=subprocess.STDOUT))
    ended = [p.wait(timeout=900) for p in procs]
    for log in logs:
        log.close()
    if any(ended):
        print((out / ('%s-node-0.log' % tag)).read_text()[-3000:]); sys.exit(1)
    results = [json.loads((out / ('%s-result-%d.json' % (tag, me))).read_text()) for me in range(4)]
    for i, s in enumerate(scenarios):
        key = 'streams' if 'streams' in results[0]['scenarios'][i] else 'tokens'
        assert all(r['scenarios'][i][key] == results[0]['scenarios'][i][key] for r in results), (s['name'], 'the nodes disagree')
    return results[0]['scenarios']


scenarios = []
for name, extra in copies.items():
    scenarios.append(dict(name='one-%s' % name, prompt=prompt, **base, **extra))
for name, extra in copies.items():
    scenarios.append(dict(name='split-%s' % name, prompt=prompt, split_from=24, **base, **extra))
for name, extra in copies.items():
    scenarios.append(dict(name='join-%s' % name, prompt=prompt, join=long, join_after=3, join_tokens=8, **base, **extra))
first = run(scenarios, 'copies', 48520)
by = {s['name']: r for s, r in zip(scenarios, first)}
for s, r in zip(scenarios, first):
    extra = ''
    if 'copied' in r:
        extra = 'copied rounds %(rounds)d, drafts %(drafts)d, taken %(taken)d' % r['copied']
    print('%-15s %s' % (s['name'], extra))
for group, key in (('one', 'tokens'), ('split', 'tokens'), ('join', 'streams')):
    for name in copies:
        assert by['%s-%s' % (group, name)][key] == by['%s-plain' % group][key], (group, name, 'writes other tokens')
    assert by['%s-copy1x15' % group]['copied']['rounds'] > 0, (group, 'nothing was copied')
    assert by['%s-plain' % group]['copied']['rounds'] == 0, (group, 'copied where told not to')
    assert by['%s-default' % group]['copy_drafts'] == [6, 7] and by['%s-default' % group]['copied'] == by['%s-copy6x7' % group]['copied'], (group, 'the default is not 6 matching, 7 copied')
    print('%-5s every way of copying the same tokens' % group)

# the program's own switch
off = run([dict(name='flag-off', prompt=prompt, **base)], 'flag', 48580, '--no-copy-drafts')[0]
assert off['copy_drafts'] is None and off['copied']['rounds'] == 0 and off['tokens'] == by['one-plain']['tokens'], off['copy_drafts']
print('--no-copy-drafts: nothing copied, the same tokens')

# copied rounds no longer than the links take without an acknowledgement: (the settings, the most drafts of a round)
limits = {'jumbo': (dict(datagram=8192), 7), 'exact': (dict(wire='f32'), 9), 'noflight': (dict(overlap=False), 3)}
scenarios = []
for name, (settings, _) in limits.items():
    for way in ('plain', 'copy1x15'):
        scenarios.append(dict(name='%s-%s' % (name, way), prompt=prompt, **{**base, **settings, **copies[way]}))
third = run(scenarios, 'limits', 48540)
by.update({s['name']: r for s, r in zip(scenarios, third)})
for name, (_, most) in limits.items():
    got = by['%s-copy1x15' % name]
    longest = max(int(k) for k in got['by_drafts'])
    assert got['tokens'] == by['%s-plain' % name]['tokens'], (name, 'writes other tokens')
    assert got['copied']['rounds'] > 0 and longest == most, (name, longest, got['copied'])
    print('%-9s copied rounds %d, the longest round %d drafts (the limit %d): the same tokens' % (name, got['copied']['rounds'], longest, most))

# long rounds, every draft right: the continuation just written, as drafts
known = by['one-plain']['tokens']
scenarios = [dict(name='known-%d' % k, prompt=prompt, drafts=k, drafts_from=known, copy_drafts=False, **base) for k in (3, 7, 15)]
second = run(scenarios, 'known', 48560)
for s, r in zip(scenarios, second):
    assert r['tokens'] == known, (s['name'], 'writes other tokens')
    print('%-9s by drafts a round (rounds, tokens): %s' % (s['name'], {k: (v['rounds'], v['tokens']) for k, v in r['by_drafts'].items()}))
print('ok: every node the same tokens, copied drafts, their limits and long rounds of known drafts the same tokens')
