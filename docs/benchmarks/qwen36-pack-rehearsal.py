"""PERF-318 rehearsal: 2 processes of the node program with a stand-in: the new measurement switches (6-bit codes read packed, the pool's and the sums' turning, silent sums) alone and with several users; every
way but the silent one writes the same tokens on both nodes and as the plain way. Usage: python pack_rehearse.py PROGRAM MODEL_DIR OUT_DIR"""
import json, os, pathlib, random, subprocess, sys

program, model, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), pathlib.Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
random.seed(18)
prompts = [[random.randrange(4096) for _ in range(n)] for n in (30, 20, 24, 16)]
net = dict(wire='int4', datagram=1436, link={'mbps': 1000, 'mtu': 1500, 'switch': True})
ways = [('plain', {}), ('packed', dict(packed=True)), ('pool0', dict(pool_spin_us=0)), ('overlap', dict(overlap_spin_us=20)), ('silent', dict(silent=True)), ('silentpacked', dict(silent=True, packed=True))]
scenarios = [dict(name='warm', prompt=prompts[0], tokens=8)]
scenarios += [dict(name='one-%s' % w, prompt=prompts[0], tokens=12, **net, **e) for w, e in ways if not e.get('silent')]
scenarios += [dict(name='four-%s' % w, prompt=prompts[0], others=prompts[1:], tokens=8, **net, **e) for w, e in ways]
(out / 'scenarios.json').write_text(json.dumps(scenarios))
procs, logs = [], []
for me in range(2):
    log = open(out / ('node-%d.log' % me), 'w'); logs.append(log)
    procs.append(subprocess.Popen([program, '--model', model, '--nodes', '2', '--me', str(me), '--hosts', '127.0.0.1,127.0.0.1', '--bind', '127.0.0.1', '--base-port', '49100', '--secret', 'cd' * 32,
                                   '--no-placement', '--startup-secs', '120', '--threads', '2', '--scenarios', str(out / 'scenarios.json'), '--out', str(out / ('result-%d.json' % me))], stdout=log, stderr=subprocess.STDOUT))
ended = [p.wait(timeout=1500) for p in procs]
for log in logs:
    log.close()
if any(ended):
    print((out / 'node-0.log').read_text()[-3000:]); sys.exit(1)
print([l for l in (out / 'node-0.log').read_text().splitlines() if 'packed' in l][:1])
results = [json.loads((out / ('result-%d.json' % me)).read_text())['scenarios'] for me in range(2)]
by = {}
for i, s in enumerate(scenarios[1:], 1):
    got = results[0][i]
    assert results[1][i]['tokens'] == got['tokens'], (s['name'], 'the nodes disagree')
    kind = s['name'].split('-')[0]
    if not s.get('silent'):
        by.setdefault(kind, got['tokens'])
        assert got['tokens'] == by[kind], (s['name'], 'other tokens than the plain way')
    p = got['per_pass_ms']
    print('%-18s %6.1f tok/s | pass %6.1f ms mixer %5.1f experts %5.1f waiting %5.1f head %4.1f' % (s['name'], got['tokens_per_second'], p['total'], p['mixer'], p['experts'], p['exchange'], p['head']))
print('ok')
