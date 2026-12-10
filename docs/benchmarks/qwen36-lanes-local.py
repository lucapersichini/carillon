"""PERF-320 local: users written together on 2 processes of the node program with a stand-in and an emulated 1 Gbit/s, as now against computed by lanes, a row a part, the order mirrored twice; every way the same
tokens on both nodes and as each other. Usage: python lanes_local.py PROGRAM MODEL_DIR OUT_DIR [USERS ...]"""
import json, os, pathlib, random, subprocess, sys

program, model, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), pathlib.Path(sys.argv[3])
counts = [int(u) for u in sys.argv[4:]] or [4, 8]
out.mkdir(parents=True, exist_ok=True)
random.seed(20)
prompts = [[random.randrange(4096) for _ in range(60)] for _ in range(16)]
net = dict(wire='int4', datagram=1436, link={'mbps': 1000, 'mtu': 1500, 'switch': True}, time_rounds=True)
scenarios = [dict(name='warm', prompt=prompts[0], tokens=8)]
for users in counts:
    for run, order in (('a', ('now', 'lanes')), ('b', ('lanes', 'now')), ('c', ('now', 'lanes')), ('d', ('lanes', 'now'))):
        scenarios += [dict(name='u%d-%s-%s' % (users, way, run), prompt=prompts[0], others=prompts[1:users], tokens=32, lanes=way == 'lanes', **net) for way in order]
(out / 'scenarios.json').write_text(json.dumps(scenarios))
procs, logs = [], []
for me in range(2):
    log = open(out / ('node-%d.log' % me), 'w'); logs.append(log)
    procs.append(subprocess.Popen([program, '--model', model, '--nodes', '2', '--me', str(me), '--hosts', '127.0.0.1,127.0.0.1', '--bind', '127.0.0.1', '--base-port', '48900', '--secret', 'cd' * 32,
                                   '--no-placement', '--startup-secs', '120', '--threads', '2', '--scenarios', str(out / 'scenarios.json'), '--out', str(out / ('result-%d.json' % me))], stdout=log, stderr=subprocess.STDOUT))
ended = [p.wait(timeout=2400) for p in procs]
for log in logs:
    log.close()
if any(ended):
    print((out / 'node-0.log').read_text()[-3000:]); sys.exit(1)
results = [json.loads((out / ('result-%d.json' % me)).read_text())['scenarios'] for me in range(2)]
ways, reference = {}, {}
for i, s in enumerate(scenarios[1:], 1):
    got = results[0][i]
    assert results[1][i]['tokens'] == got['tokens'], (s['name'], 'the nodes disagree')
    users, way = s['name'].split('-')[0], s['name'].split('-')[1]
    reference.setdefault(users, got['streams'])
    assert got['streams'] == reference[users], (s['name'], 'other tokens')
    p = got['per_pass_ms']
    ways.setdefault((users, way), []).append((got['tokens_per_second'], p['total'], p['mixer'], p['experts'], p['exchange']))
print('same tokens every way, both nodes')
for (users, way), runs in ways.items():
    mean = [sum(r[k] for r in runs) / len(runs) for k in range(5)]
    print('%-3s %-6s %6.1f tok/s together (%s) | pass %6.1f ms: mixer %5.1f experts %5.1f waiting %5.1f' % (users, way, mean[0], ', '.join('%.1f' % r[0] for r in runs), mean[1], mean[2], mean[3], mean[4]))
