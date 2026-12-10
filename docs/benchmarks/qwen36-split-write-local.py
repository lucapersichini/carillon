"""PERF-332: writing beyond a split attention's length, four processes of qwen-ring-node on one PC over UDP with an emulated 1 Gbit/s card (4-bit wire), a stand-in: a 600-token prompt, then 96 tokens with three
drafts forced every round, a part a row; below the split's length and beyond it (split from 256), with the sums of the rows in flight and not (before PERF-332 they never flew beyond the split), each twice with
the order mirrored. Every node the same tokens; the two ways of each place the same tokens.
Usage: python qwen36-split-write-local.py PROGRAM MODEL_DIR OUT_DIR [LINK_DELAY_US]
A MODEL_DIR with "tiny" in its name is taken for the tiny test checkpoint (vocabulary 128, no integer kernel); else a stand-in with a vocabulary of 4,096. The secret on the command line is a test value."""
import json, os, pathlib, random, subprocess, sys

program, model, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), pathlib.Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
random.seed(32)
tiny = 'tiny' in sys.argv[2]
prompt = [random.randrange(128 if tiny else 4096) for _ in range(600)]
net = dict(wire='int4', datagram=1436, link={'mbps': 1000, 'mtu': 1500, 'switch': True}, drafts=3, round_parts=4)
if tiny:
    net.update(int='none', more='none')
ways = [('below-flight', dict(overlap=True)), ('below-turns', dict(overlap=False)), ('beyond-flight', dict(overlap=True, split_from=256)), ('beyond-turns', dict(overlap=False, split_from=256))]
scenarios = [dict(name='warm', prompt=prompt[:200], tokens=8, **({'int': 'none', 'more': 'none'} if tiny else {}))]
for order, chosen in enumerate((ways, ways[::-1])):
    scenarios += [dict(name='%s-%d' % (n, order), prompt=prompt, tokens=96, **net, **e) for n, e in chosen]
(out / 'scenarios.json').write_text(json.dumps(scenarios))
procs, logs = [], []
for me in range(4):
    log = open(out / ('node-%d.log' % me), 'w'); logs.append(log)
    procs.append(subprocess.Popen([program, '--model', model, '--nodes', '4', '--me', str(me), '--hosts', ','.join(['127.0.0.1'] * 4), '--bind', '127.0.0.1', '--base-port', '48880', '--secret', 'cd' * 32,
                                   '--no-placement', '--no-time-rounds', '--startup-secs', '240', '--threads', '1'] + (['--link-delay-us', sys.argv[4]] if len(sys.argv) > 4 else []) + [ '--scenarios', str(out / 'scenarios.json'), '--out', str(out / ('result-%d.json' % me))], stdout=log, stderr=subprocess.STDOUT))
ended = [p.wait(timeout=560) for p in procs]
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
    p = got['per_pass_ms']
    rounds = got.get('by_drafts') or {}
    n = sum(v['rounds'] for v in rounds.values())
    print('%-17s %5.1f tok/s | round of 3 drafts %s ms (middle) | a pass: total %5.1f, mixer %5.1f, experts %5.1f, waiting %5.1f, in sums %5.1f (%s sums)'
          % (s['name'], got['tokens_per_second'], '%.1f' % rounds['3']['ms_p50'] if '3' in rounds else '-', p['total'], p['mixer'], p['experts'], p['exchange'], p['summing'], p['sums']))
assert all(len(v) == 1 for v in tokens.values()), 'the ways of a place wrote other tokens'
print('ok')
