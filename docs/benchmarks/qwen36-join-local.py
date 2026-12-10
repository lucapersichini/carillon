"""PERF-324: two processes of qwen-ring-node on one PC run the "join" scenario (a long text joining while users write) with a stand-in, an emulated 1 Gbit/s card. Usage: python qwen36-join-local.py PROGRAM MODEL_DIR OUT_DIR"""
import json, os, pathlib, random, subprocess, sys

program, model, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), pathlib.Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
random.seed(24)
prompts = [[random.randrange(4096) for _ in range(n)] for n in (24, 30)]
long_text = [random.randrange(4096) for _ in range(600)]
net = dict(wire='int4', datagram=1436, link={'mbps': 1000, 'mtu': 1500, 'switch': True})
scenarios = [dict(name='warm', prompt=prompts[0], tokens=8),
             dict(name='join-2', prompt=prompts[0], others=prompts[1:], tokens=320, join=long_text, join_after=4, join_tokens=8, **net),
             dict(name='join-1', prompt=prompts[0], tokens=320, join=long_text, join_after=4, join_tokens=8, **net),
             dict(name='join-2-whole', prompt=prompts[0], others=prompts[1:], tokens=320, join=long_text, join_after=4, join_tokens=8, read_piece=1048576, **net)]
(out / 'scenarios.json').write_text(json.dumps(scenarios))
procs, logs = [], []
for me in range(2):
    log = open(out / ('node-%d.log' % me), 'w'); logs.append(log)
    procs.append(subprocess.Popen([program, '--model', model, '--nodes', '2', '--me', str(me), '--hosts', '127.0.0.1,127.0.0.1', '--bind', '127.0.0.1', '--base-port', '48660', '--secret', 'cd' * 32,
                                   '--no-placement', '--startup-secs', '180', '--threads', '2', '--scenarios', str(out / 'scenarios.json'), '--out', str(out / ('result-%d.json' % me))], stdout=log, stderr=subprocess.STDOUT))
ended = [p.wait(timeout=500) for p in procs]
for log in logs:
    log.close()
if any(ended):
    print((out / 'node-0.log').read_text()[-3000:]); sys.exit(1)
results = [json.loads((out / ('result-%d.json' % me)).read_text())['scenarios'] for me in range(2)]
for i, s in enumerate(scenarios[1:], 1):
    got = results[0][i]
    assert results[1][i]['tokens'] == got['tokens'], (s['name'], 'the nodes disagree')
    print('%-13s nodes agree; read %4.0f tok/s in %5.1f s; users tok/s before %5.1f during %5.1f after %5.1f; longest wait %5.0f ms; steps %d'
          % (s['name'], got['read_tokens_per_second'], got['join_ms'] / 1e3, got['users_tokens_per_second_before'], got['users_tokens_per_second_during'], got['users_tokens_per_second_after'], got['users_longest_wait_ms'], got['steps']))
assert results[0][1]['streams'] == results[0][3]['streams'], 'other tokens read in whole passes'
print('ok: the same streams read in pieces and in whole passes')
