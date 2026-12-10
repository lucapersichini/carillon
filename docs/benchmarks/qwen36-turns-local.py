"""PERF-324: turns served together by the node's own protocol, a long text joining while others write: two processes of qwen-ring-node on this PC with a stand-in, an emulated 1 Gbit/s card, the 4-bit wire.
Two conversations write (a turn each, a connection each); once the first has written 20 tokens a long text joins as a third turn; a fourth connection asks the first conversation for 5 tokens more while its turn is
under way, and a turn with nothing to write on from. Every conversation must write the tokens it writes alone (a run of its own, one turn after another). Then the same with the text read in whole passes
(--read-piece 1048576), which holds the writers back while each pass is read, as before there were pieces.
Usage: python qwen36-turns-local.py PROGRAM MODEL_DIR [LONG_TOKENS] [RUNS] [PIECES]; PIECES: rows of a piece, or "whole", by commas (32,whole)"""
import json, os, random, socket, subprocess, sys, tempfile, threading, time

program, model = os.path.abspath(sys.argv[1]), sys.argv[2]
long_tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
runs = int(sys.argv[4]) if len(sys.argv) > 4 else 1
variants = (sys.argv[5] if len(sys.argv) > 5 else '32,whole').split(',')
random.seed(24)
prompts = [[random.randrange(4096) for _ in range(n)] for n in (24, 30)]
long_text = [random.randrange(4096) for _ in range(long_tokens)]
WRITES, AFTER_JOIN, MORE = 400, 16, 5


def ring(port, extra, log):
    nodes = [subprocess.Popen([program, '--model', model, '--nodes', '2', '--me', str(me), '--hosts', '127.0.0.1,127.0.0.1', '--bind', '127.0.0.1', '--base-port', str(port), '--secret', 'ab' * 32, '--wire', 'int4',
                               '--link-mbps', '1000', '--link-delay-us', '100', '--no-time-rounds', '--no-placement', '--startup-secs', '120', '--converse', '127.0.0.1:%d' % (port + 100)] + extra,
                              stdout=open(log + '-%d.log' % me, 'w'), stderr=subprocess.STDOUT) for me in (0, 1)]
    return nodes


def connect(port, nodes):
    for _ in range(600):
        try:
            return socket.create_connection(('127.0.0.1', port + 100), timeout=900)
        except OSError:
            assert all(n.poll() is None for n in nodes), 'a node ended at the start'
            time.sleep(0.5)
    raise RuntimeError('no connection')


class Client:
    """A connection with the answers of its requests read in a thread: (seconds, answer)."""

    def __init__(self, connection):
        self.stream = connection.makefile('rw', encoding='utf-8', newline='\n')
        self.answers, self.done, self.change = [], 0, threading.Condition()
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        try:
            for line in self.stream:
                answer = json.loads(line)
                with self.change:
                    self.answers.append((time.monotonic(), answer))
                    self.done += 'token' not in answer
                    self.change.notify_all()
        except (OSError, ValueError):
            pass  # the node ended

    def send(self, request):
        self.sent = time.monotonic()
        self.stream.write(json.dumps(request) + '\n')
        self.stream.flush()

    def wait(self, what, seconds=900):
        with self.change:
            assert self.change.wait_for(lambda: what(self), seconds), 'no answer in time'

    def tokens(self):
        return [a['token'] for _, a in self.answers if 'token' in a]


def alone(port, log):
    nodes = ring(port, [], log)
    try:
        c = Client(connect(port, nodes))
        wrote, count = {}, 0
        for k, text, most in ((0, prompts[0], WRITES), (0, [], MORE), (1, prompts[1], WRITES), (2, long_text, AFTER_JOIN)):
            c.send({'conversation': k}); count += 1; c.wait(lambda c: c.done == count)
            at = len(c.answers)
            c.send({'append': text, 'max_new': most}); count += 1; c.wait(lambda c: c.done == count)
            got = c.answers[at:]
            assert 'error' not in got[-1][1], got[-1][1]
            wrote.setdefault(k, []).extend(a['token'] for _, a in got if 'token' in a)
            if text is long_text:
                alone_first_ms = got[-1][1]['first_ms']
        c.send({'quit': True})
        for n in nodes:
            n.wait(timeout=60)
    finally:
        for n in nodes:
            if n.poll() is None:
                n.kill()
    return wrote, alone_first_ms


def served(port, extra, log):
    nodes = ring(port, extra, log)
    try:
        first = connect(port, nodes)
        a, b, c, d = (Client(first), Client(connect(port, nodes)), Client(connect(port, nodes)), Client(connect(port, nodes)))
        a.send({'turn': 0, 'append': prompts[0], 'max_new': WRITES})
        b.send({'turn': 1, 'append': prompts[1], 'max_new': WRITES})
        a.wait(lambda c: len(c.tokens()) >= 20)
        b.wait(lambda c: len(c.tokens()) >= 1)
        c.send({'turn': 2, 'append': long_text, 'max_new': AFTER_JOIN})
        d.send({'turn': 5, 'max_new': 3})
        d.wait(lambda x: x.done == 1)
        assert 'error' in d.answers[0][1], d.answers[0]
        d.send({'turn': 0, 'max_new': MORE})
        for client, count in ((a, 1), (b, 1), (c, 1), (d, 2)):
            client.wait(lambda x: x.done == count)
        ends = {name: client.answers[-1][1] for name, client in (('a', a), ('b', b), ('c', c), ('d', d))}
        assert all(e.get('done') for e in ends.values()), ends
        wrote = {0: a.tokens() + d.tokens(), 1: b.tokens(), 2: c.tokens()}
        joined, read = c.sent, next(t for t, x in c.answers if 'token' in x)
        writers = sorted(t for client in (a, b) for t, x in client.answers if 'token' in x)
        start = writers[2]
        before = [t for t in writers if start < t <= joined]
        during = [t for t in writers if joined < t <= read]
        after = [t for t in writers if t > read]
        gaps = [y - x for x, y in zip([joined] + during, during + [min([t for t in writers if t > read] or [read])])]
        stats = dict(read_s=read - joined, read_tokens_per_second=long_tokens / (read - joined), before=len(before) / max(joined - start, 1e-9), during=len(during) / (read - joined),
                     after=len(after) / max(writers[-1] - read, 1e-9) if after else 0.0, longest_wait_s=max(gaps), reader_first_ms=ends['c']['first_ms'])
        # the node's other requests still work, and only after the turns
        a.send({'conversation': 1}); a.wait(lambda x: x.done == 2)
        assert a.answers[-1][1].get('conversation') == 1, a.answers[-1]
        a.send({'quit': True})
        for n in nodes:
            n.wait(timeout=60)
    finally:
        for n in nodes:
            if n.poll() is None:
                n.kill()
    return wrote, stats


logs = tempfile.mkdtemp(prefix='turns-')
want, alone_first = alone(48600, os.path.join(logs, 'alone'))
print('alone: the long text of %d tokens read and its first token written in %.1f s (%.0f tokens a second)' % (long_tokens, alone_first / 1e3, long_tokens * 1e3 / alone_first), flush=True)
port = 48610
for run in range(runs):
    ways = [('whole-passes', ['--read-piece', '1048576']) if v == 'whole' else ('pieces-' + v, ['--read-piece', v]) for v in variants]
    for name, extra in ways if run % 2 == 0 else ways[::-1]:
        wrote, s = served(port, extra, os.path.join(logs, '%s-%d' % (name, run)))
        port += 2
        for k in want:
            assert wrote[k] == want[k], (name, 'conversation %d wrote other tokens' % k, len(wrote[k]), len(want[k]))
        print('%-13s same tokens | text read in %5.1f s (%4.0f tokens a second) | writers together, tokens a second: before %5.1f, while it was read %5.1f, after %5.1f | their longest wait %.2f s'
              % (name, s['read_s'], s['read_tokens_per_second'], s['before'], s['during'], s['after'], s['longest_wait_s']), flush=True)
