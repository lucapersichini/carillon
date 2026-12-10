"""PERF-312: conversations written together through the node's own protocol: two nodes of qwen-ring-node on this PC with the stand-in. Four conversations each read a prompt and write: all together in one pass, and
the same one after another (turns) in a run of its own; every conversation must write the same tokens both ways. Times with an emulated card whose delay makes the exchange a large part, as on a ring.
Usage: python together_local.py PROGRAM MODEL_DIR [DELAY_US]"""
import json, os, random, socket, subprocess, sys, time

program, model = os.path.abspath(sys.argv[1]), sys.argv[2]
delay = sys.argv[3] if len(sys.argv) > 3 else '300'


def run(requests, port):
    nodes = [subprocess.Popen([program, '--model', model, '--nodes', '2', '--me', str(me), '--hosts', '127.0.0.1,127.0.0.1', '--bind', '127.0.0.1', '--base-port', str(port), '--secret', 'ab' * 32, '--wire', 'int4',
                               '--link-mbps', '1000', '--link-delay-us', delay, '--no-time-rounds', '--no-placement', '--startup-secs', '60', '--converse', '127.0.0.1:%d' % (port + 100)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for me in (0, 1)]
    answers = []
    try:
        for _ in range(240):
            try:
                connection = socket.create_connection(('127.0.0.1', port + 100), timeout=300)
                break
            except OSError:
                assert all(n.poll() is None for n in nodes)
                time.sleep(0.5)
        stream = connection.makefile('rw', encoding='utf-8', newline='\n')
        for request in requests:
            stream.write(json.dumps(request) + '\n')
            stream.flush()
            tokens = {}
            while True:
                last = json.loads(stream.readline())
                if 'token' in last:
                    tokens.setdefault(last.get('conversation', -1), []).append(last['token'])
                    continue
                break
            assert 'error' not in last, last
            answers.append((tokens, last))
        for n in nodes:
            n.wait(timeout=60)
    finally:
        for n in nodes:
            if n.poll() is None:
                n.kill()
    return answers


random.seed(4)
prompts = [[random.randrange(4096) for _ in range(24)] for _ in range(4)]
tokens = 48
for count in (2, 4):
    chosen = prompts[:count]
    together = run([{'together': [{'conversation': k, 'append': p} for k, p in enumerate(chosen)], 'max_new': tokens}, {'quit': True}], 48900 + count)
    turns_requests = []
    for k, p in enumerate(chosen):
        turns_requests += [{'conversation': k}, {'append': p, 'max_new': tokens}]
    turns = run(turns_requests + [{'quit': True}], 49000 + count)
    for k in range(count):
        alone = turns[2 * k + 1][0][-1]
        assert together[0][0][k] == alone, (count, k, together[0][0][k][:8], alone[:8])
    t_together = together[0][1]['ms']
    t_turns = sum(turns[2 * k + 1][1]['ms'] for k in range(count))
    print('%d conversations, %d tokens each, same tokens both ways: together %.0f ms (%.1f tokens a second in all), in turns %.0f ms (%.1f): %.2f times' % (
        count, tokens, t_together, count * tokens * 1e3 / t_together, t_turns, count * tokens * 1e3 / t_turns, t_turns / t_together), flush=True)
