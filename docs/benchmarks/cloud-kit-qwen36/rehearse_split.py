"""The split run's scenarios, shrunk to the stand-in, on 16 processes of the Linux node program with split node files (WSL): every node must write the same tokens in every scenario, one node starting late.
Usage (in WSL): python3 rehearse_split.py PROGRAM BUNDLES_DIR SCENARIOS OUT_DIR"""
import json
import pathlib
import subprocess
import sys
import time

program, bundles, scenarios_file, out = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]), pathlib.Path(sys.argv[4])
out.mkdir(parents=True, exist_ok=True)
SIZES = {33: 33, 4000: 400, 16000: 900, 32000: 1300}
shrunk = []
for s in json.loads(scenarios_file.read_text(encoding='utf-8')):
    s = dict(s, prompt=[t % 4096 for t in s['prompt']][:SIZES[len(s['prompt'])]], tokens=6, stop=[])
    # the lengths the split applies from, shrunk like the prompts: the default (8,192) to 500
    if s.get('split_from', 8192) == 8192:
        s['split_from'] = 500
    # this PC's WSL drops datagrams above 1,500 bytes on its loopback
    s.setdefault('datagram', 1436)
    shrunk.append(s)
(out / 'scenarios.json').write_text(json.dumps(shrunk))
procs, logs = [], []
try:
    for me in range(16):
        if me == 15:
            time.sleep(5)
        log = open(out / ('node-%d.log' % me), 'w')
        logs.append(log)
        procs.append(subprocess.Popen([program, '--bundle', str(bundles / ('node-%02d-of-16.bundle' % me)), '--nodes', '16', '--me', str(me), '--hosts', ','.join(['127.0.0.1'] * 16), '--bind', '127.0.0.1', '--base-port', '48000',
                                       '--secret', 'ab' * 32, '--no-placement', '--startup-secs', '300', '--threads', '1', '--datagram-bytes', '1436', '--scenarios', str(out / 'scenarios.json'), '--out', str(out / ('result-%d.json' % me))],
                                      stdout=log, stderr=subprocess.STDOUT))
    ended = [p.wait(timeout=900) for p in procs]
finally:
    for p in procs:
        if p.poll() is None:
            p.kill()
    for log in logs:
        log.close()
if any(ended):
    me = next(i for i, code in enumerate(ended) if code)
    print((out / ('node-%d.log' % me)).read_text()[-1500:])
    sys.exit(1)
results = [json.loads((out / ('result-%d.json' % me)).read_text())['scenarios'] for me in range(16)]
for i, s in enumerate(shrunk):
    written = [r[i].get('written', r[i].get('tokens')) for r in results]
    assert all(w == written[0] for w in written), (s['name'], 'the nodes disagree')
    a = results[0][i]
    print('%-24s prompt %5d, wire %-4s split from %-6s read %6.0f ms: all 16 agree' % (s['name'], len(s['prompt']), a['network']['wire'], a.get('split_from'), a['prefill_ms']))
print('ok')
