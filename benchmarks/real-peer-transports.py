"""Matched real-expert process checks. Python is development-only, not the runtime."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lab', type=Path, required=True,
                        help='Existing real-peers.py lab with disjoint even/odd roots')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--trials', type=int, choices=range(1, 9), default=3)
    args = parser.parse_args()
    lab, out = args.lab.resolve(), args.output.resolve()
    binary = Path('target/release/examples/real-peer.exe').resolve()
    roots = [lab/'even', lab/'odd']
    names = ['even', 'odd']
    for root in roots:
        for name in ('catalog.json', 'oracle.json', 'identity/cert.der', 'identity/key.der'):
            if not (root/name).is_file():
                raise ValueError(f'missing prepared file: {root/name}')
    if (roots[0]/'catalog.json').read_bytes() != (roots[1]/'catalog.json').read_bytes():
        raise ValueError('catalogs differ')
    if (roots[0]/'oracle.json').read_bytes() != (roots[1]/'oracle.json').read_bytes():
        raise ValueError('oracles differ')
    oracle = json.loads((roots[0]/'oracle.json').read_text())
    if not 1 <= len(oracle['samples']) <= 16:
        raise ValueError('invalid oracle sample count')
    for parity, root in enumerate(roots):
        expected = {f'expert-{key}.safetensors' for key in oracle['experts']
                    if int(key) % 2 == parity}
        if {p.name for p in root.glob('expert-*.safetensors')} != expected:
            raise ValueError('expert placement is not the exact disjoint subset')
    out.mkdir(parents=True, exist_ok=False)
    summary = dict(status='running', scope='same-host process correctness and diagnostic timings',
                   physical_lan=False, trials=args.trials,
                   binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(), reports=[])

    def save():
        (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')

    save()
    try:
        for trial in range(args.trials):
            for server_index in ([0, 1] if trial % 2 == 0 else [1, 0]):
                transports = ['tls', 'quic'] if (trial+server_index) % 2 == 0 else ['quic', 'tls']
                for transport in transports:
                    server, client = roots[server_index], roots[1-server_index]
                    label = f'{trial}-{names[server_index]}-{transport}'
                    process = None
                    with (out/f'{label}-server.stderr').open('w') as log:
                        try:
                            process = subprocess.Popen(
                                [str(binary), str(server), str(server/'identity'),
                                 str(client/'identity/cert.der'), 'serve', '127.0.0.1:0',
                                 names[server_index], transport], stdout=subprocess.PIPE,
                                stderr=log, text=True)
                            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                                ready = pool.submit(process.stdout.readline)
                                try:
                                    address = json.loads(ready.result(timeout=15))['address']
                                except Exception:
                                    process.kill()
                                    raise
                            start = time.perf_counter()
                            run = subprocess.run(
                                [str(binary), str(client), str(client/'identity'),
                                 str(server/'identity/cert.der'), 'check', address,
                                 names[1-server_index], transport], capture_output=True,
                                text=True, timeout=30)
                            elapsed = time.perf_counter()-start
                            (out/f'{label}-client.stdout').write_text(run.stdout)
                            (out/f'{label}-client.stderr').write_text(run.stderr)
                            if run.returncode:
                                raise ValueError(f'{label}: {run.stderr}')
                            process.wait(timeout=10)
                            if process.returncode:
                                raise ValueError(f'{label}: provider exit {process.returncode}')
                            result = json.loads(run.stdout)
                            if (result['status'] != 'passed' or result['transport'] != transport
                                    or len(result['samples']) != len(oracle['samples'])
                                    or result['connections'] != 1
                                    or result['reused_requests'] != result['requests']-1
                                    or any(s['remote_experts'] <= 0 or s['output_elements'] != 2048
                                           for s in result['samples'])):
                                raise ValueError(f'{label}: incomplete validation/session reuse')
                            summary['reports'].append(dict(trial=trial, transport=transport,
                                server=names[server_index], client=names[1-server_index],
                                process_seconds=elapsed, result=result))
                            save()
                        finally:
                            if process is not None and process.poll() is None:
                                process.kill()
                                process.wait(timeout=5)
        summary['status'] = 'passed'
    except Exception as error:
        summary['status'] = 'failed'
        summary['error'] = str(error)
        raise
    finally:
        save()
    print(json.dumps(dict(status=summary['status'], process_cases=len(summary['reports']),
                         output_elements=sum(s['output_elements'] for r in summary['reports']
                                             for s in r['result']['samples']))))


if __name__ == '__main__':
    main()
