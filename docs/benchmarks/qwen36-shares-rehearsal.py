"""PERF-322 rehearsal: 4 processes of the node program over UDP (groups of four) with a stand-in: users written together, rows a part in groups of four, and in parts with their sums by shares (one part: one sum
after another; two and four parts: in flight). Every node must write the same tokens; every way by shares of a count of users the same streams (each value is rounded alone, however the rows are grouped).
Usage: python shares_rehearse.py PROGRAM MODEL_DIR OUT_DIR"""
import json, os, pathlib, random, subprocess, sys

program, model, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), pathlib.Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
random.seed(22)
prompts = [[random.randrange(4096) for _ in range(n)] for n in (30, 20, 24, 16, 28, 18, 22, 26)]
net = dict(wire='int4', datagram=1436, link={'mbps': 1000, 'mtu': 1500, 'switch': True})
scenarios = [dict(name='warm', prompt=prompts[0], tokens=8)]
for users, ways in ((4, (('rows', {}), ('s1', dict(together_parts=1, scatter=True)), ('s2', dict(together_parts=2, scatter=True)), ('s4', dict(scatter=True)))),
                    (8, (('rows', {}), ('s2', dict(together_parts=2, scatter=True)), ('s4', dict(together_parts=4, scatter=True)), ('s8', dict(scatter=True))))):
    scenarios += [dict(name='u%d-%s' % (users, w), prompt=prompts[0], others=prompts[1:users], tokens=12, **net, **e) for w, e in ways]
(out / 'scenarios.json').write_text(json.dumps(scenarios))
procs, logs = [], []
for me in range(4):
    log = open(out / ('node-%d.log' % me), 'w'); logs.append(log)
    procs.append(subprocess.Popen([program, '--model', model, '--nodes', '4', '--me', str(me), '--hosts', ','.join(['127.0.0.1'] * 4), '--bind', '127.0.0.1', '--base-port', '48700', '--secret', 'cd' * 32,
                                   '--no-placement', '--startup-secs', '180', '--threads', '2', '--scenarios', str(out / 'scenarios.json'), '--out', str(out / ('result-%d.json' % me))], stdout=log, stderr=subprocess.STDOUT))
ended = [p.wait(timeout=1500) for p in procs]
for log in logs:
    log.close()
if any(ended):
    print((out / 'node-0.log').read_text()[-3000:]); sys.exit(1)
results = [json.loads((out / ('result-%d.json' % me)).read_text())['scenarios'] for me in range(4)]
shares = {}
for i, s in enumerate(scenarios[1:], 1):
    got = results[0][i]
    assert all(r[i]['tokens'] == got['tokens'] for r in results), (s['name'], 'the nodes disagree')
    if s.get('scatter'):
        users = s['name'].split('-')[0]
        shares.setdefault(users, got['streams'])
        assert got['streams'] == shares[users], (s['name'], 'other tokens than the other ways by shares')
    p = got['per_pass_ms']
    sent = sum(r[i]['links_delta']['sent'] for r in results)
    print('%-8s nodes agree; datagrams %6d; %6.1f tok/s | pass %6.1f ms: mixer %5.1f experts %5.1f waiting %5.1f' % (s['name'], sent, got['tokens_per_second'], p['total'], p['mixer'], p['experts'], p['exchange']))
print('ok: every way by shares of a count of users the same streams')
