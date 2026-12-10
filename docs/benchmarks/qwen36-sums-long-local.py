"""PERF-327: long sums alone between two or four processes of qwen-ring-node on one PC (--time-sums), with an emulated 1 Gbit/s card (1,436-byte datagrams) and with the bare loopback (1,436 and 8,192 bytes).
Usage: python qwen36-sums-long-local.py PROGRAM MODEL_DIR OUT_DIR [NODES]"""
import json, os, pathlib, subprocess, sys

program, model, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), pathlib.Path(sys.argv[3])
nodes = int(sys.argv[4]) if len(sys.argv) > 4 else 2
out.mkdir(parents=True, exist_ok=True)
ways = [('card-1g', dict(wire='int4', datagram=1436, link={'mbps': 1000, 'mtu': 1500, 'switch': True})), ('loopback-1436', dict(wire='int4', datagram=1436)), ('loopback-8192', dict(wire='int4', datagram=8192))]
for name, net in ways:
    (out / (name + '.json')).write_text(json.dumps([dict(name=name, prompt=[1, 2], tokens=1, time_sums=True, **net)]))
    procs, logs = [], []
    for me in range(nodes):
        log = open(out / ('%s-node-%d.log' % (name, me)), 'w'); logs.append(log)
        procs.append(subprocess.Popen([program, '--model', model, '--nodes', str(nodes), '--me', str(me), '--hosts', ','.join(['127.0.0.1'] * nodes), '--bind', '127.0.0.1', '--base-port', '48720', '--secret', 'cd' * 32,
                                       '--no-placement', '--no-time-rounds', '--startup-secs', '180', '--threads', '1', '--scenarios', str(out / (name + '.json')), '--out', str(out / ('%s-result-%d.json' % (name, me)))],
                                      stdout=log, stderr=subprocess.STDOUT))
    ended = [p.wait(timeout=400) for p in procs]
    for log in logs:
        log.close()
    if any(ended):
        print((out / (name + '-node-0.log')).read_text()[-2000:]); sys.exit(1)
    for line in (out / (name + '-node-0.log')).read_text().splitlines():
        if 'alone takes' in line:
            print(line.replace('node 0: ', ''), flush=True)
