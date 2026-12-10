"""Several conversations through the node's own protocol: two nodes of qwen-ring-node on this PC with the stand-in and `--converse`; conversation 0 and 1 write in turns; each must write what it writes alone in
a run of its own. Usage: python conversations_local.py PROGRAM MODEL_DIR"""
import json, socket, subprocess, sys, time

import os
program, model = os.path.abspath(sys.argv[1]), sys.argv[2]


def run(requests, port):
    nodes = [subprocess.Popen([program, '--model', model, '--nodes', '2', '--me', str(me), '--hosts', '127.0.0.1,127.0.0.1', '--bind', '127.0.0.1', '--base-port', str(port), '--secret', 'ab' * 32,
                               '--no-time-rounds', '--no-placement', '--wire', 'q8', '--startup-secs', '60', '--converse', '127.0.0.1:%d' % (port + 100)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for me in (0, 1)]
    answers = []
    try:
        for _ in range(240):
            try:
                connection = socket.create_connection(('127.0.0.1', port + 100), timeout=120)
                break
            except OSError:
                assert all(n.poll() is None for n in nodes), nodes[0].stdout.read()[-2000:]
                time.sleep(0.5)
        stream = connection.makefile('rw', encoding='utf-8', newline='\n')
        for request in requests:
            stream.write(json.dumps(request) + '\n')
            stream.flush()
            tokens, last = [], None
            while True:
                last = json.loads(stream.readline())
                if 'token' in last:
                    tokens.append(last['token'])
                    continue
                break
            answers.append((tokens, last))
            if request.get('quit'):
                break
        for n in nodes:
            n.wait(timeout=60)
    finally:
        for n in nodes:
            if n.poll() is None:
                n.kill()
    assert all(n.returncode == 0 for n in nodes), nodes[0].stdout.read()[-2000:]
    return answers


a1, a2, b1, b2 = [11, 22, 33, 44, 55, 66], [77, 88], [101, 202, 303], [404]
together = run([{'append': a1, 'max_new': 6}, {'conversation': 1}, {'append': b1, 'max_new': 5}, {'conversation': 0}, {'append': a2, 'max_new': 6}, {'conversation': 1}, {'append': b2, 'max_new': 5},
                {'close': 1}, {'close': 9}, {'conversation': 0}, {'close': 1}, {'quit': True}], 48600)
first = run([{'append': a1, 'max_new': 6}, {'append': a2, 'max_new': 6}, {'quit': True}], 48650)
second = run([{'append': b1, 'max_new': 5}, {'append': b2, 'max_new': 5}, {'quit': True}], 48700)
for tokens, last in together:
    print(tokens, json.dumps(last)[:90])
print('alone 0', [x[0] for x in first]); print('alone 1', [x[0] for x in second])
assert [together[0][0], together[4][0]] == [first[0][0], first[1][0]], 'conversation 0 differs from alone'
assert [together[2][0], together[6][0]] == [second[0][0], second[1][0]], 'conversation 1 differs from alone'
assert 'error' in together[7][1] and 'error' in together[8][1] and together[10][1].get('held') == [0], 'closing'
print('ok: each conversation wrote what it writes alone')
