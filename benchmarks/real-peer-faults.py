"""Bounded real-peer failure probes; requires a completed real-peers.py lab."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import shutil
import socket
import subprocess
import time
import threading


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lab', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--transport', choices=('tls', 'quic'), default='tls')
    a = p.parse_args()
    lab, out = a.lab.resolve(), a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    even, odd = lab/'even', lab/'odd'
    binary = Path('target/release/examples/real-peer.exe').resolve()
    init = Path('target/release/mesh-peer.exe').resolve()
    wrong, missing = out/'wrong-catalog', out/'missing-weights'
    for root in (wrong, missing):
        root.mkdir()
        for name in ('catalog.json', 'router.safetensors', 'oracle.json'):
            shutil.copyfile(even/name, root/name)
    catalog = json.loads((wrong/'catalog.json').read_text())
    catalog['revision'] += '-incompatible-probe'
    (wrong/'catalog.json').write_text(json.dumps(catalog))
    alien = out/'alien-identity'
    subprocess.run([str(init), 'init-identity', str(alien)], check=True,
                   capture_output=True, timeout=15)
    cases = [('catalog-mismatch', even, wrong, odd/'identity'),
             ('untrusted-certificate', even, odd, alien),
             ('missing-remote-weights', missing, odd, odd/'identity'),
             ('disconnected-peer', None, odd, odd/'identity'),
             ('silent-peer-timeout', None, odd, odd/'identity')]
    reports = []
    for name, root, client, identity in cases:
        process = None
        listener = None
        sleeper = None
        with (out/f'{name}-server.stderr').open('w') as log:
            try:
                if root:
                    process = subprocess.Popen([str(binary), str(root), str(even/'identity'),
                        str(odd/'identity/cert.der'), 'serve', '127.0.0.1:0', 'even', a.transport],
                        stdout=subprocess.PIPE, stderr=log, text=True)
                    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                        pending = pool.submit(process.stdout.readline)
                        try:
                            address = json.loads(pending.result(timeout=15))['address']
                        except Exception:
                            process.kill()
                            raise
                elif name == 'silent-peer-timeout':
                    listener = socket.socket(type=socket.SOCK_DGRAM if a.transport == 'quic'
                                             else socket.SOCK_STREAM)
                    listener.bind(('127.0.0.1', 0))
                    if a.transport == 'tls':
                        listener.listen(1)
                    listener.settimeout(10)
                    address = f'127.0.0.1:{listener.getsockname()[1]}'
                    def accept_without_tls():
                        with listener.accept()[0] as stream:
                            stream.settimeout(8)
                            try:
                                while stream.recv(8192):
                                    pass
                            except TimeoutError:
                                pass
                    if a.transport == 'tls':
                        sleeper = threading.Thread(target=accept_without_tls, daemon=True)
                        sleeper.start()
                else:
                    with socket.socket(type=socket.SOCK_DGRAM if a.transport == 'quic'
                                       else socket.SOCK_STREAM) as bound:
                        bound.bind(('127.0.0.1', 0))
                        address = f'127.0.0.1:{bound.getsockname()[1]}'
                start = time.perf_counter()
                run = subprocess.run([str(binary), str(client), str(identity),
                    str(even/'identity/cert.der'), 'check', address, 'odd', a.transport],
                    capture_output=True, text=True, timeout=15)
                elapsed = time.perf_counter()-start
                (out/f'{name}-client.stderr').write_text(run.stderr)
                (out/f'{name}-client.stdout').write_text(run.stdout)
                if run.returncode != 2 or run.stdout or not run.stderr.strip():
                    raise ValueError(f'{name}: failure was not propagated: {run}')
                expected = {'catalog-mismatch': 'remote model mismatch',
                            'missing-remote-weights': 'remote expert error 1',
                            'untrusted-certificate': 'fatal alert',
                            'disconnected-peer': 'timed out',
                            'silent-peer-timeout': '10060'}
                if a.transport == 'quic':
                    expected.update({'untrusted-certificate': 'connection lost',
                                     'disconnected-peer': 'QUIC request deadline',
                                     'silent-peer-timeout': 'QUIC request deadline'})
                if expected[name] not in run.stderr:
                    raise ValueError(f'{name}: unexpected failure: {run.stderr}')
                if name in ('disconnected-peer', 'silent-peer-timeout') and not 1.5 < elapsed < 6:
                    raise ValueError(f'{name}: timeout outside diagnostic bounds: {elapsed}')
                reports.append(dict(case=name, seconds=elapsed, exit_code=run.returncode,
                    stdout_empty=not run.stdout, error=run.stderr.strip()))
            finally:
                if sleeper:
                    sleeper.join(timeout=10)
                    if sleeper.is_alive():
                        raise ValueError('silent peer did not stop')
                if listener:
                    listener.close()
                if process and process.poll() is None:
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
    (out/'summary.json').write_text(json.dumps(dict(transport=a.transport, reports=reports), indent=2))
    print(json.dumps(reports, indent=2))


if __name__ == '__main__':
    main()
