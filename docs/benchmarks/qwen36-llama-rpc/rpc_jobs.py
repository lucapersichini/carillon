#!/usr/bin/env python3
"""The jobs of the RPC comparison ON THE NODE (Amazon Linux 2023, Python 3.9, standard library only), called through SSM as the stack's own jobs are:

    MESH_MOE_CLOUD_LAB=1 python3 /opt/mesh-moe-pilot/cloud-bin/rpc_jobs.py --job-b64 <base64 of a JSON spec of at most 10 KiB>

It reuses the single-VM kit's llama_jobs.py (verify, prepare, status, upload) and adds what sixteen machines need. Commands (the spec's `command`; the launcher is rpc_run.py):
  rpc-verify        the programs the launcher put on the node: SHA-256 of each, the CPU flags the znver4 build needs, `--version`
  rpc-net           the link of the ring's emulation on this node's own interface: MTU 1500 and a token bucket at 1000 Mbit/s (tc tbf); `tc` is looked for, then asked of dnf (the S3 gateway endpoint serves the AL2023 repositories)
  rpc-nettest       a TCP test between two nodes on the port the stack's security group allows: 50 one-byte round trips, then 6 seconds of bulk sending (role `serve` on one node, `send` on the other, at the same time)
  rpc-serve         a detached unit running llama.cpp's `ggml-rpc-server` on this node (port 17881, four threads, its own tensor cache)
  rpc-serve-status  the unit, the port, the log's tail;   rpc-serve-stop  stops it
  rpc-smoke         rpc_measure.py on the TINY models through the servers of ALL the nodes (a few minutes, before a byte of the real model is paid for)
  rpc-prepare       the GGUF files from the stack's bucket onto this node's disk (llama_jobs.prepare)
  rpc-start         a detached unit runs rpc_measure.py with the spec;   rpc-status / rpc-upload as the single-VM kit's
  rpc-probe         the server's memory and its processor use over a 5-second window, and the node's load
Nothing here measures the model's speed itself; nothing is claimed here."""
import argparse
import base64
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import llama_jobs as L      # noqa: E402

RPC_UNIT = 'mesh-moe-rpc'
SERVER = L.BIN / 'llama' / 'ggml-rpc-server'
PRIVATE = re.compile(r'(10\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}|127\.0\.0\.1)')      # the nodes' private addresses (127.0.0.1 only for the rehearsal on the laptop)
TC_PATH = '/usr/sbin:/sbin:/usr/bin:/bin'


def _tool(name):
    """A program by the job's own PATH first, then the sbin folders SSM's PATH may lack; the bare name when neither has it (the call then fails with its own message)."""
    return shutil.which(name) or shutil.which(name, path=TC_PATH) or name
RPC_LOG = L.WORK / 'rpc-server.log'


def _unit_state(unit):
    return subprocess.run(['systemctl', 'is-active', unit], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=10).stdout.strip() or 'unknown'


# ---------------------------------------------------------------- rpc-net
def net(spec):
    rate, mtu, burst, latency = (int(spec[k]) for k in ('rate_mbit', 'mtu', 'burst_kb', 'latency_ms'))
    if not (100 <= rate <= 10000 and 1280 <= mtu <= 9001 and 16 <= burst <= 8192 and 1 <= latency <= 200):
        raise ValueError('net: bounds')
    route = L.call([_tool('ip'), '-o', 'route', 'show', 'default'], timeout=20).stdout
    found = re.search(r'\bdev (\S+)', route)
    if not found or not re.fullmatch(r'[a-z0-9]{2,15}', found.group(1)):
        raise RuntimeError('no default interface in: ' + route[:200])
    dev = found.group(1)
    tc = shutil.which('tc') or shutil.which('tc', path=TC_PATH)      # the job's own PATH first, then the sbin folders SSM's PATH may lack
    dnf = None
    if not tc:
        r = L.call(['dnf', '-y', 'install', 'iproute-tc'], timeout=240, check=False)
        dnf = ((r.stdout + r.stderr)[-600:], r.returncode)
        tc = shutil.which('tc') or shutil.which('tc', path=TC_PATH)
    if not tc:
        raise RuntimeError('no tc on the node (dnf: %s)' % (dnf,))
    before = L.call([tc, 'qdisc', 'show', 'dev', dev], timeout=20).stdout
    link_before = L.call([_tool('ip'), '-o', 'link', 'show', 'dev', dev], timeout=20).stdout
    L.call([_tool('ip'), 'link', 'set', 'dev', dev, 'mtu', str(mtu)], timeout=20)
    time.sleep(3)      # the interface may reset for a moment on a new MTU
    L.call([tc, 'qdisc', 'replace', 'dev', dev, 'root', 'tbf', 'rate', '%dmbit' % rate, 'burst', '%dkb' % burst, 'latency', '%dms' % latency], timeout=20)
    after = L.call([tc, '-s', 'qdisc', 'show', 'dev', dev], timeout=20).stdout
    link = L.call([_tool('ip'), '-o', 'link', 'show', 'dev', dev], timeout=20).stdout
    if 'tbf' not in after or ('mtu %d' % mtu) not in link:
        raise RuntimeError('the shaping is not in place: %s | %s' % (after[-300:], link[-200:]))
    return dict(dev=dev, tc=tc, dnf=dnf, qdisc_before=before[-300:], link_before=link_before[-300:], qdisc_after=after[-500:], link_after=link[-300:])


# ---------------------------------------------------------------- rpc-nettest
def nettest(spec):
    role, port, seconds = spec['role'], int(spec['port']), int(spec.get('seconds', 6))
    if role not in ('serve', 'send') or not 1024 <= port <= 65535 or not 1 <= seconds <= 30:
        raise ValueError('nettest: bounds')
    if role == 'serve':
        srv = socket.socket()
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(('0.0.0.0', port))
        srv.listen(1)
        srv.settimeout(int(spec.get('wait', 90)))
        conn, _ = srv.accept()
        conn.settimeout(60)
        for _ in range(50):
            b = conn.recv(1)
            if not b:
                raise RuntimeError('the peer closed during the round trips')
            conn.sendall(b)
        got, began = 0, time.monotonic()
        while True:
            chunk = conn.recv(1 << 20)
            if not chunk:
                break
            got += len(chunk)
        took = time.monotonic() - began
        return dict(role='serve', bytes=got, seconds=round(took, 3), mbit_received=round(got * 8 / took / 1e6, 1) if took else None)
    host = spec['host']
    if not PRIVATE.fullmatch(host):
        raise ValueError('nettest: host')
    deadline = time.monotonic() + int(spec.get('wait', 90))
    while True:
        try:
            conn = socket.create_connection((host, port), timeout=10)
            break
        except OSError:
            if time.monotonic() > deadline:
                raise
            time.sleep(1)
    conn.settimeout(60)
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    rtts = []
    for _ in range(50):
        t0 = time.monotonic()
        conn.sendall(b'x')
        conn.recv(1)
        rtts.append((time.monotonic() - t0) * 1000)
    rtts.sort()
    block = b'\0' * (1 << 20)
    sent, began = 0, time.monotonic()
    while time.monotonic() - began < seconds:
        conn.sendall(block)
        sent += len(block)
    took = time.monotonic() - began
    conn.shutdown(socket.SHUT_WR)
    conn.close()
    return dict(role='send', bytes=sent, seconds=round(took, 3), mbit_sent=round(sent * 8 / took / 1e6, 1), rtt_ms_median=round(rtts[25], 3), rtt_ms_p90=round(rtts[45], 3), rtt_ms_max=round(rtts[-1], 3))


# ---------------------------------------------------------------- rpc-serve
def serve(spec):
    port, threads, memory, minutes = int(spec['port']), int(spec['threads']), int(spec['memory_gib']), int(spec['minutes'])
    if not (1024 <= port <= 65535 and 1 <= threads <= 16 and 2 <= memory <= 14 and 10 <= minutes <= 200):
        raise ValueError('serve: bounds')
    if not SERVER.is_file():
        raise ValueError('not staged: ggml-rpc-server')
    if _unit_state(RPC_UNIT) in ('active', 'activating'):
        raise ValueError('the server is already running')
    L.WORK.mkdir(parents=True, exist_ok=True)
    L.call(['systemd-run', '--unit=' + RPC_UNIT, '--collect', '--property=RuntimeMaxSec=%d' % (minutes * 60), '--property=MemoryMax=%dG' % memory, '--property=MemorySwapMax=0', '--property=LimitNOFILE=65536',
            '--property=StandardOutput=append:' + str(RPC_LOG), '--property=StandardError=append:' + str(RPC_LOG), '--setenv=HOME=/root', '--', str(SERVER), '-H', '0.0.0.0', '-p', str(port), '-t', str(threads), '-c'], timeout=30)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        listening = subprocess.run([_tool('ss'), '-ltn', 'sport = :%d' % port], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=10).stdout
        if (':%d' % port) in listening:
            return dict(started=True, unit=_unit_state(RPC_UNIT), port=port, log_tail=RPC_LOG.read_text(errors='replace')[-400:] if RPC_LOG.exists() else '')
        if _unit_state(RPC_UNIT) not in ('active', 'activating'):
            break
        time.sleep(1)
    raise RuntimeError('the server did not listen on %d: %s' % (port, RPC_LOG.read_text(errors='replace')[-800:] if RPC_LOG.exists() else ''))


def serve_status(spec):
    port = int(spec.get('port', 17881))
    listening = subprocess.run([_tool('ss'), '-ltn', 'sport = :%d' % port], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=10).stdout
    return dict(unit=_unit_state(RPC_UNIT), listening=(':%d' % port) in listening, log_tail=RPC_LOG.read_text(errors='replace')[-600:] if RPC_LOG.exists() else '')


def serve_stop(spec):
    subprocess.run(['systemctl', 'stop', RPC_UNIT], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60)
    return dict(unit=_unit_state(RPC_UNIT))


# ---------------------------------------------------------------- rpc-smoke / rpc-start
def _measure_spec(spec, name, minutes):
    m = L.full_spec(spec, name, minutes)
    servers = spec['measure']['servers']
    if not isinstance(servers, list) or not 1 <= len(servers) <= 16 or any(not re.fullmatch(r'(10\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}|127\.0\.0\.1):[0-9]{4,5}', s) for s in servers):
        raise ValueError('servers')
    m['servers'] = servers
    return m


def smoke(spec):
    name = spec['name']
    if not L.NAME.fullmatch(name) or not 3 <= spec['minutes'] <= 30:
        raise ValueError('smoke name/minutes')
    m = _measure_spec(dict(spec, measure=dict(spec['measure'], rehearse=True)), name, spec['minutes'])
    L.OUT.mkdir(parents=True, exist_ok=True)
    spec_path = L.WORK / (name + '-spec.json')
    spec_path.write_text(json.dumps(m))
    began = time.monotonic()
    r = L.call([sys.executable, HERE / 'rpc_measure.py', '--spec', spec_path], timeout=spec['minutes'] * 60 + 120, env=dict(os.environ, MESH_MOE_CLOUD_LAB='1', PYTHONUNBUFFERED='1'), check=False)
    result_path = L.OUT / (name + '.json')
    if not result_path.exists():
        raise RuntimeError('the smoke test wrote no result (exit %s): %s' % (r.returncode, (r.stderr or r.stdout)[-1500:]))
    result = json.loads(result_path.read_text())
    steps = [dict(step=s['step'], ok=s.get('ok'), skipped=s.get('skipped'), seconds=s.get('seconds'), error=s.get('error')) for s in result.get('steps', [])]
    sessions = [dict(label=s['label'], load_seconds=s.get('load_seconds'), errors=(s.get('log') or {}).get('errors', [])[:3]) for s in result.get('sessions', [])]
    return dict(seconds=round(time.monotonic() - began, 1), returncode=r.returncode, complete=result.get('complete'), steps=steps, sessions=sessions, notes=result.get('notes', [])[:12], stopped_by=result.get('stopped_by'))


def start(spec):
    name = spec['name']
    if not L.NAME.fullmatch(name) or (L.OUT / (name + '.json')).exists():
        raise ValueError('name or existing result')
    unit_minutes, memory = spec['minutes'], spec['memory_gib']
    if type(unit_minutes) is not int or not 10 <= unit_minutes <= 200 or type(memory) is not int or not 2 <= memory <= 14:
        raise ValueError('bounds')
    if not (L.BIN / 'llama' / 'llama-server').is_file():
        raise ValueError('not staged: llama-server')
    m = _measure_spec(spec, name, unit_minutes - 3)
    for mod in m['models']:
        if not Path(mod['path']).is_file():
            raise ValueError('prepare has not run: ' + mod['file'])
    L.OUT.mkdir(parents=True, exist_ok=True)
    spec_path = L.WORK / (name + '-spec.json')
    spec_path.write_text(json.dumps(m))
    log = L.WORK / (name + '.log')
    L.call(['systemd-run', '--unit=' + L.UNIT, '--collect', '--property=RuntimeMaxSec=%d' % (unit_minutes * 60), '--property=MemoryMax=%dG' % memory, '--property=MemorySwapMax=0', '--property=LimitMEMLOCK=infinity',
            '--property=LimitNOFILE=65536', '--property=StandardOutput=append:' + str(log), '--property=StandardError=append:' + str(log), '--', 'env', 'MESH_MOE_CLOUD_LAB=1', 'PYTHONUNBUFFERED=1',
            sys.executable, HERE / 'rpc_measure.py', '--spec', spec_path], timeout=30)
    return dict(started=name, measure_minutes=unit_minutes - 3)


# ---------------------------------------------------------------- rpc-probe
def _ticks(pid):
    fields = Path('/proc/%d/stat' % pid).read_text().rsplit(')', 1)[1].split()
    return int(fields[11]) + int(fields[12])      # utime + stime


def probe(spec):
    pids = [int(p) for p in subprocess.run(['pgrep', '-f', 'ggml-rpc-server'], capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=10).stdout.split()]
    pids = [p for p in pids if p != os.getpid() and 'ggml-rpc-server' in Path('/proc/%d/cmdline' % p).read_text(errors='replace')]
    window = float(spec.get('window', 5))
    t0 = {p: _ticks(p) for p in pids}
    cpu0 = [int(x) for x in Path('/proc/stat').read_text().splitlines()[0].split()[1:]]
    time.sleep(window)
    cpu1 = [int(x) for x in Path('/proc/stat').read_text().splitlines()[0].split()[1:]]
    hz = os.sysconf('SC_CLK_TCK')
    out = []
    for p in pids:
        status = Path('/proc/%d/status' % p).read_text()
        keep = {k: int(re.search(r'^%s:\s+([0-9]+)' % k, status, re.M).group(1)) for k in ('VmHWM', 'VmRSS') if re.search(r'^%s:\s+([0-9]+)' % k, status, re.M)}
        out.append(dict(pid=p, cpu_percent_of_one_core=round((_ticks(p) - t0[p]) / hz / window * 100, 1), **keep))
    total = sum(cpu1) - sum(cpu0)
    idle = (cpu1[3] + cpu1[4]) - (cpu0[3] + cpu0[4])
    mem = re.search(r'^MemAvailable:\s+([0-9]+)', Path('/proc/meminfo').read_text(), re.M)
    return dict(servers=out, window_s=window, node_cpu_busy_percent=round((1 - idle / total) * 100, 1) if total else None, load=Path('/proc/loadavg').read_text().split()[:3], mem_available_kib=int(mem.group(1)) if mem else None)


def job(spec, bucket=None, region=None):
    L.guard()
    command = spec['command']
    if command == 'rpc-verify':
        return L.verify(spec)
    if command == 'rpc-net':
        return net(spec)
    if command == 'rpc-nettest':
        return nettest(spec)
    if command == 'rpc-serve':
        return serve(spec)
    if command == 'rpc-serve-status':
        return serve_status(spec)
    if command == 'rpc-serve-stop':
        return serve_stop(spec)
    if command == 'rpc-smoke':
        return smoke(spec)
    if command == 'rpc-prepare':
        return L.prepare(spec, bucket, region)
    if command == 'rpc-start':
        return start(spec)
    if command == 'rpc-status':
        return L.status(spec)
    if command == 'rpc-upload':
        return L.upload(spec, bucket, region)
    if command == 'rpc-probe':
        return probe(spec)
    raise ValueError('unknown rpc job')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--job-b64', required=True)
    a = ap.parse_args()
    if len(a.job_b64) > 32768:
        raise ValueError('job bound')
    spec = json.loads(base64.b64decode(a.job_b64, validate=True))
    print(json.dumps(job(spec, spec.get('bucket'), spec.get('region'))))
