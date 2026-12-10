"""PERF-328 to PERF-330: two processes of qwen-ring-node on one PC read a prompt of 2,048 tokens, an emulated 1 Gbit/s card, the 4-bit wire: as before (codes read at every pass, two parts), the signed kernel,
and the signed kernel with the reading lanes, in turn (the order turned the second time). Every node and every way the same token. Usage: python qwen36-read-two-local.py PROGRAM MODEL_DIR OUT_DIR [TOKENS]"""
import json, os, pathlib, random, subprocess, sys

program, model, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), pathlib.Path(sys.argv[3])
tokens = int(sys.argv[4]) if len(sys.argv) > 4 else 2048
out.mkdir(parents=True, exist_ok=True)
random.seed(30)
prompt = [random.randrange(4096) for _ in range(tokens)]
net = dict(wire='int4', datagram=1436, link={'mbps': 1000, 'mtu': 1500, 'switch': True}, draft=False)
ways = [('before', dict(signed=False)), ('signed', dict()), ('signed-lanes', dict(read_lanes=True))]
scenarios = [dict(name='warm', prompt=prompt[:300], tokens=1)]
for order, chosen in enumerate((ways, ways[::-1], ways)):
    scenarios += [dict(name='%s-%d' % (n, order), prompt=prompt, tokens=1, **net, **e) for n, e in chosen]
(out / 'scenarios.json').write_text(json.dumps(scenarios))
procs, logs = [], []
for me in range(2):
    log = open(out / ('node-%d.log' % me), 'w'); logs.append(log)
    procs.append(subprocess.Popen([program, '--model', model, '--nodes', '2', '--me', str(me), '--hosts', '127.0.0.1,127.0.0.1', '--bind', '127.0.0.1', '--base-port', '48760', '--secret', 'cd' * 32,
                                   '--no-placement', '--no-time-rounds', '--startup-secs', '180', '--threads', '2', '--scenarios', str(out / 'scenarios.json'), '--out', str(out / ('result-%d.json' % me))], stdout=log, stderr=subprocess.STDOUT))
ended = [p.wait(timeout=560) for p in procs]
for log in logs:
    log.close()
if any(ended):
    print((out / 'node-0.log').read_text()[-3000:]); sys.exit(1)
results = [json.loads((out / ('result-%d.json' % me)).read_text())['scenarios'] for me in range(2)]
first = None
for i, s in enumerate(scenarios[1:], 1):
    got = results[0][i]
    assert results[1][i]['tokens'] == got['tokens'], (s['name'], 'the nodes disagree')
    first = first or got['tokens']
    assert got['tokens'] == first, (s['name'], 'another token')
    p = got['prefill_per_pass_ms']
    rows = p['rows'] / max(p['passes'], 1)
    print('%-16s %6.1f tokens a second | a pass of %4.0f rows: total %6.0f ms, mixer %5.0f, experts %5.0f, waiting %5.0f, in the sums %5.0f (%d of them)'
          % (s['name'], got['prefill_tokens_per_second'], rows, p['total'], p['mixer'], p['experts'], p['exchange'], p['summing'], p['sums']))
print('ok: every way the same token on both nodes')
