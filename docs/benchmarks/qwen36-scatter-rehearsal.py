"""PERF-316 rehearsal: 4 processes of the node program over UDP (groups of four) with a stand-in: users written together with their rows in one and two parts, with the sums scattered and in groups of four; every
node must write the same tokens in every scenario. Usage: python scatter_rehearse.py PROGRAM MODEL_DIR OUT_DIR"""
import json, os, pathlib, random, subprocess, sys

program, model, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), pathlib.Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
random.seed(16)
prompts = [[random.randrange(4096) for _ in range(n)] for n in (40, 30, 24, 36, 20, 28, 32, 22)]
net = dict(wire='int4', datagram=1436, link={'mbps': 1000, 'mtu': 1500, 'switch': True})
scenarios = [dict(name='warm', prompt=prompts[0], tokens=8)]
for users, parts in ((4, 1), (4, 2), (8, 2)):
    for scatter in (False, True):
        scenarios.append(dict(name='u%d-p%d-%s' % (users, parts, 'scattered' if scatter else 'fours'), prompt=prompts[0], others=prompts[1:users], tokens=16, together_parts=parts, scatter=scatter, **net))
(out / 'scenarios.json').write_text(json.dumps(scenarios))
procs, logs = [], []
for me in range(4):
    log = open(out / ('node-%d.log' % me), 'w'); logs.append(log)
    procs.append(subprocess.Popen([program, '--model', model, '--nodes', '4', '--me', str(me), '--hosts', ','.join(['127.0.0.1'] * 4), '--bind', '127.0.0.1', '--base-port', '49900', '--secret', 'cd' * 32,
                                   '--no-placement', '--startup-secs', '180', '--threads', '1', '--scenarios', str(out / 'scenarios.json'), '--out', str(out / ('result-%d.json' % me))], stdout=log, stderr=subprocess.STDOUT))
ended = [p.wait(timeout=1500) for p in procs]
for log in logs:
    log.close()
if any(ended):
    print((out / 'node-0.log').read_text()[-3000:]); sys.exit(1)
results = [json.loads((out / ('result-%d.json' % me)).read_text())['scenarios'] for me in range(4)]
for i, s in enumerate(scenarios[1:], 1):
    got = results[0][i]
    assert all(r[i]['tokens'] == got['tokens'] for r in results), (s['name'], 'the nodes disagree')
    p = got['per_pass_ms']
    sent = sum(r[i]['links_delta']['sent'] for r in results)
    print('%-16s nodes agree; datagrams %6d; %.1f tok/s | pass %.1f ms: waiting %.1f mixer %.1f experts %.1f' % (s['name'], sent, got['tokens_per_second'], p['total'], p['exchange'], p['mixer'], p['experts']))
print('ok')
