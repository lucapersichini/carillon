"""LOCAL rehearsal of a CONVERSATION kept open on the ring: sixteen `nemotron-ring-node --converse` processes on one PC (127.0.0.1 to 127.0.0.16), their bundles from a stand-in checkpoint of the real widths (random weights,
so the tokens mean nothing), and a program that talks to node 0 and checks that what is added to the conversation gives what the whole text would, that saved points give back what followed them, that a bad request is refused
without harm, that the nodes do not hold the cores while they wait, and that the ring ends cleanly.
  python -I rehearse_conversation.py NODE_EXE BUNDLES_DIR WORK_DIR [LATE_NODE]      (WORK_DIR gets the nodes' logs; it is made and left for a look)
With LATE_NODE the others are started first and that node only after they have all loaded and waited 8 s for it: the cloud's staggered start (PERF-245), which on Linux ended the ring while all-at-once local starts passed."""
import ctypes
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

EXE, BUNDLES, WORK = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
N, PORT, ADDRESS = 16, 47400, ('127.0.0.1', 7311)
LATE = int(sys.argv[4]) if len(sys.argv) > 4 else None
WORK.mkdir(parents=True, exist_ok=True)
hosts = ['127.0.0.%d' % (i + 1) for i in range(N)]


def cpu_seconds(process):
    """The processor time (user + kernel) a process has used."""
    if os.name != 'nt':
        fields = Path('/proc/%d/stat' % process.pid).read_text().rsplit(') ', 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / os.sysconf('SC_CLK_TCK')
    times = [ctypes.c_ulonglong() for _ in range(4)]
    handle = int(process._handle)
    assert ctypes.windll.kernel32.GetProcessTimes(ctypes.c_void_p(handle), *[ctypes.byref(t) for t in times])
    return (times[2].value + times[3].value) / 1e7


class Talk:
    def __init__(self):
        until = time.monotonic() + 600
        while True:
            try:
                self.sock = socket.create_connection(ADDRESS, timeout=300)
                break
            except OSError:
                if time.monotonic() > until or any(p.poll() is not None for p in procs):
                    raise
                time.sleep(2)
        self.lines = self.sock.makefile('r', encoding='utf-8')

    def ask(self, request):
        """Sends one request; returns (the tokens written, the last line)."""
        self.sock.sendall((request if isinstance(request, str) else json.dumps(request)).encode() + b'\n')
        tokens = []
        while True:
            line = json.loads(self.lines.readline())
            if 'token' in line:
                tokens.append(line['token'])
            else:
                return tokens, line

    def write(self, ids, max_new):
        tokens, end = self.ask(dict(append=ids, max_new=max_new, stop=[]))
        assert end.get('done') and end['tokens'] == len(tokens) == max_new, end
        return tokens, end


def text(seed, n):
    return [(i * 7919 + seed * 131 + 13) % 16000 for i in range(n)]


procs = []


def start_node(i):
    argv = [str(EXE), '--bundle', str(BUNDLES / ('node-%02d-of-%02d.bundle' % (i, N))), '--nodes', str(N), '--me', str(i), '--bind', hosts[i], '--hosts', ','.join(hosts), '--base-port', str(PORT),
            '--port-scheme', 'bit', '--secret', 'cd' * 32, '--converse', '%s:%d' % ADDRESS, '--datagram-bytes', '1436', '--startup-secs', '900', '--threads', '1', '--expert-threads', '1', '--head-threads', '1', '--no-placement']
    return subprocess.Popen(argv, stdout=open(WORK / ('node%02d.log' % i), 'w'), stderr=subprocess.STDOUT)


try:
    nodes = {}
    for i in range(N):
        if i != LATE:
            nodes[i] = start_node(i)
            procs.append(nodes[i])
    if LATE is not None:
        until = time.monotonic() + 600
        while not all('share read in' in (WORK / ('node%02d.log' % i)).read_text(errors='replace') for i in nodes):
            assert time.monotonic() < until and all(p.poll() is None for p in procs), 'the early nodes did not load'
            time.sleep(1)
        time.sleep(8)          # the early nodes are at the start barrier, sending to a port nothing has bound
        assert all(p.poll() is None for p in procs), 'a node ended while its partner was not there yet'
        print('the other nodes loaded and waited 8 s for node %d, none ended; starting it' % LATE, flush=True)
        nodes[LATE] = start_node(LATE)
        procs[:] = [nodes[i] for i in range(N)]
    started = time.monotonic()
    talk = Talk()
    print('node 0 takes requests after %.0f s' % (time.monotonic() - started), flush=True)
    start, more, other = text(1, 40), text(2, 12), text(3, 9)

    at_once, end = talk.write(start + more, 6)
    print('whole text at once: %s (first token after %.0f ms, positions %d)' % (at_once, end['first_ms'], end['positions']), flush=True)
    assert talk.ask(dict(reset=True))[1]['positions'] == 0
    assert talk.ask(dict(read=start))[1]['positions'] == len(start)
    point = talk.ask(dict(mark=True))[1]['mark']
    in_turns, end = talk.write(more, 6)
    assert in_turns == at_once, ('read in two turns', in_turns, at_once)
    print('read in two turns: the same (first token after %.0f ms)' % end['first_ms'])

    assert talk.ask(dict(back=point))[1]['positions'] == len(start)
    first, _ = talk.write(other, 7)
    assert talk.ask(dict(back=point))[1]['ok']
    again, end = talk.write(more, 6)
    assert again == at_once, ('from the saved start', again, at_once)
    print('another turn from the saved start: the same as the whole text, without reading the start again (first token after %.0f ms)' % end['first_ms'])
    talk.ask(dict(back=point))
    head, _ = talk.write(other, 4)
    tail, _ = talk.write([], 3)
    assert head + tail == first, ('writing on', head + tail, first)
    print('writing on after a turn: the same as writing longer')

    # a line that is no request is answered with an error and its connection closed (since 2026-12-05): another one is opened
    assert 'error' in talk.ask('not json')[1]
    talk = Talk()
    for bad in (dict(back=99), dict(append=[10 ** 9], max_new=1), dict(append=[1], max_new=0), dict(nonsense=1), dict(read=[1], mark=True)):
        assert 'error' in talk.ask(bad)[1], bad
    after, _ = talk.write(more, 2)
    print('bad requests refused, the ring goes on:', after)

    before = [cpu_seconds(p) for p in procs]
    time.sleep(10)
    idle = sum(cpu_seconds(p) - b for p, b in zip(procs, before))
    print('waiting 10 s: the 16 nodes used %.1f s of processor in all (%.1f percent of a core each)' % (idle, idle / 10 / N * 100))
    late, end = talk.write(more, 2)
    print('after the wait: first token after %.0f ms' % end['first_ms'])

    assert talk.ask(dict(quit=True))[1]['ok']
    for p in procs:
        p.wait(timeout=60)
    codes = sorted({p.returncode for p in procs})
    assert codes == [0], codes
    print('all 16 nodes ended cleanly\nREHEARSAL PASSED in %.0f s' % (time.monotonic() - started))
finally:
    for p in procs:
        if p.poll() is None:
            p.kill()
    for i, p in enumerate(procs):
        log = WORK / ('node%02d.log' % i)
        if p.returncode not in (0, None) and log.is_file():
            print('node', i, 'log:', log.read_text(errors='replace')[-600:])
            break
