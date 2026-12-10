"""PERF-315, local: several conversations written together on 2 processes of the node program with an emulated 1 Gbit/s card, as until PERF-315 ("old": the threads of a pass in parts sleep while they wait for each
other, every part waits for every part at a full attention, the draft head reads each user's rows as they come), with each change alone and with all three, the order mirrored. Every way must write the same tokens.
Usage: python handoff_local.py PROGRAM MODEL_DIR OUT_DIR [USERS ...]"""
import json, os, pathlib, random, subprocess, sys, time

program, model, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), pathlib.Path(sys.argv[3])
counts = [int(u) for u in sys.argv[4:]] or [4, 8]
out.mkdir(parents=True, exist_ok=True)
random.seed(15)
prompts = [[random.randrange(4096) for _ in range(100)] for _ in range(16)]
net = dict(wire='int4', datagram=1436, link={'mbps': 1000, 'mtu': 1500, 'switch': True})
tokens = 64
old = dict(hot_handoff=False, wait_at_full=True, defer_drafting=False)
ways = [('old', old), ('hot', dict(old, hot_handoff=True)), ('full', dict(old, wait_at_full=False)), ('defer', dict(old, defer_drafting=True)), ('all', dict(hot_handoff=True))]
scenarios = [dict(name='warm', prompt=prompts[0], tokens=8)]
for users in counts:
    for run, order in (('a', ways), ('b', ways[::-1])):
        scenarios += [dict(name='u%d-%s-%s' % (users, name, run), prompt=prompts[0], others=prompts[1:users], tokens=tokens, **net, **extra) for name, extra in order]
(out / 'scenarios.json').write_text(json.dumps(scenarios))
procs, logs = [], []
port = 49700
for me in range(2):
    log = open(out / ('node-%d.log' % me), 'w'); logs.append(log)
    procs.append(subprocess.Popen([program, '--model', model, '--nodes', '2', '--me', str(me), '--hosts', '127.0.0.1,127.0.0.1', '--bind', '127.0.0.1', '--base-port', str(port), '--secret', 'ef' * 32,
                                   '--no-placement', '--startup-secs', '120', '--threads', '2', '--scenarios', str(out / 'scenarios.json'), '--out', str(out / ('result-%d.json' % me))], stdout=log, stderr=subprocess.STDOUT))
ended = [p.wait(timeout=3000) for p in procs]
for log in logs:
    log.close()
if any(ended):
    print((out / 'node-0.log').read_text()[-3000:]); sys.exit(1)
results = [json.loads((out / ('result-%d.json' % me)).read_text())['scenarios'] for me in range(2)]
summary = {}
for i, s in enumerate(scenarios[1:], 1):
    got = results[0][i]
    assert results[1][i]['tokens'] == got['tokens'], (s['name'], 'the nodes disagree')
    users, name = s['name'].split('-')[0], s['name'].split('-')[1]
    first = next(results[0][k] for k, o in enumerate(scenarios) if o['name'].startswith(users + '-'))
    assert got['streams'] == first['streams'], (s['name'], 'other tokens than the other ways')
    p = got['per_pass_ms']
    summary.setdefault((users, name), []).append((got['tokens_per_second'], p['total'], p['exchange'], p['mixer'], p['experts'], p['kept']))
print('same tokens every way, both nodes')
for (users, name), runs in summary.items():
    mean = [sum(r[k] for r in runs) / len(runs) for k in range(6)]
    print('%-3s %-6s %6.1f tok/s together (%s) | pass %6.1f ms: waiting %5.1f mixer %5.1f experts %5.1f kept %5.1f' % (users, name, mean[0], ', '.join('%.1f' % r[0] for r in runs), mean[1], mean[2], mean[3], mean[4], mean[5]))
