#!/usr/bin/env python3
"""Four independent processes, authored scalar weights only. Not a LAN benchmark."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import queue
import socket
import struct
import subprocess
import threading
import time


def tensor_file(tensors):
    header, payload = {}, bytearray()
    for name, shape, values in tensors:
        start = len(payload)
        payload.extend(struct.pack('<' + 'f' * len(values), *values))
        header[name] = dict(dtype='F32', shape=shape, data_offsets=[start, len(payload)])
    raw = json.dumps(header, separators=(',', ':')).encode()
    raw += b' ' * (-len(raw) % 8)
    return struct.pack('<Q', len(raw)) + raw + payload


def payloads():
    router = tensor_file([('router', [4, 1], [0., .25, .5, .75])])
    experts, entries = [], {}
    for i in range(4):
        data = tensor_file([(n, [1, 1], [v]) for n, v in
                            [('gate', 1. + i / 4), ('up', .5 + i / 4), ('down', .75)]])
        experts.append(data)
        entries[str(i)] = dict(sha256=hashlib.sha256(data).hexdigest(), names=['gate', 'up', 'down'])
    manifest = dict(format='mesh-gated-catalog-v1', model='authored-four-process-fixture',
                    revision='1', normalization='full-softmax', input_size=1, hidden_size=1,
                    total_experts=4, top_k=4, experts=entries,
                    router=dict(sha256=hashlib.sha256(router).hexdigest(), names=['router']))
    return router, experts, manifest


def run_mode(binaries, root, mode, failure=False):
    root.mkdir()  # Refuse to overwrite an earlier run or unrelated directory.
    router, experts, manifest = payloads()
    worker = binaries / ('resident-expert-peer.exe' if __import__('os').name == 'nt' else 'resident-expert-peer')
    probe = binaries / ('resident-four-probe.exe' if __import__('os').name == 'nt' else 'resident-four-probe')
    processes, handles, queues, readers = [], [], [], []

    def start(command, label):
        err = (root / (label + '.stderr')).open('w', encoding='utf-8')
        out = (root / (label + '.stdout')).open('w', encoding='utf-8')
        handles.extend([err, out])
        p = subprocess.Popen([str(x) for x in command], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=err, text=True, encoding='utf-8')
        processes.append(p)
        q = queue.Queue()
        def read():
            for line in p.stdout:
                out.write(line); out.flush(); q.put(line)
            q.put(None)
        thread = threading.Thread(target=read, daemon=True); thread.start(); readers.append(thread)
        queues.append(q)
        return p, q

    def record(q):
        line = q.get(timeout=30)
        if line is None:
            raise RuntimeError('process exited before its expected JSON record')
        return json.loads(line)

    try:
        for i in range(4):
            node = root / ('node' + str(i)); node.mkdir()
            (node / 'catalog.json').write_text(json.dumps(manifest), encoding='utf-8')
            (node / 'router.safetensors').write_bytes(router)
            (node / ('expert-%d.safetensors' % i)).write_bytes(experts[i])
            subprocess.run([str(worker), '--init-identity', str(node / 'identity')], check=True,
                           timeout=10, capture_output=True)
        workers, ready = [], []
        for i in range(1, 4):
            # Select a loopback port; bind failure is reported, never silently retried.
            with socket.socket() as s:
                s.bind(('127.0.0.1', 0)); port = s.getsockname()[1]
            node = root / ('node' + str(i))
            p, q = start([worker, node, node / 'identity', root / 'node0/identity/cert.der',
                          i, 4, 1, '127.0.0.1:%d' % port, mode, 2, node / 'metrics.json'], 'worker' + str(i))
            r = record(q)
            assert r['phase'] == 'ready' and r['state']['resident']['expert_ids'] == [i]
            ready.append(r)
            workers.append(dict(shard=i, address=r['address'], trust_cert=str(node / 'identity/cert.der')))
        config = root / 'config.json'
        config.write_text(json.dumps(dict(format='mesh-resident-four-v1', transport=mode,
                                         worker_sessions=2, workers=workers)), encoding='utf-8')
        p, q = start([probe, root / 'node0', root / 'node0/identity', config], 'coordinator')
        assert record(q)['phase'] == 'ready'
        # No node retains a full payload copy. Remove every owned file only after
        # admission and before executing either serial or parallel requests.
        for i in range(4):
            (root / ('node%d/expert-%d.safetensors' % (i, i))).unlink()
        if failure:
            processes[0].kill(); processes[0].wait(timeout=5)
        p.stdin.write('disconnect\n' if failure else 'execute\n'); p.stdin.flush()
        result = record(q)
        for index, process in enumerate(processes):
            code = process.wait(timeout=30)
            assert code != 0 if failure and index == 0 else code == 0
        if failure:
            assert result['expected_error'] is True and result['wall_ms'] < 25000
            a, b = result['before'], result['after']
            assert a['resident']['expert_ids'] == b['resident']['expert_ids'] == [0]
            assert a['cache']['load_attempts'] == b['cache']['load_attempts'] == 1
            assert b['cache']['hits'] - a['cache']['hits'] == 1
            return dict(transport=mode, expected_error=True, no_local_fallback=True,
                        wall_ms=result['wall_ms'], all_owned_files_removed_before_execution=True)
        comparisons = 0
        for row in result['outputs']:
            x = row['input']
            for i, actual in enumerate(row['outputs']):
                z = (1 + i / 4) * x
                gold = (z / (1 + math.exp(-z))) * ((.5 + i / 4) * x) * .75
                assert math.isclose(actual[0], gold, rel_tol=2e-6, abs_tol=1e-7)
                comparisons += 1
        states = [dict(before=result['before'], after=result['after'])]
        states += [json.loads((root / ('node%d/metrics.json' % i)).read_text(encoding='utf-8')) for i in range(1, 4)]
        for i, pair in enumerate(states):
            a, b = pair['before'], pair['after']
            assert a['resident']['expert_ids'] == b['resident']['expert_ids'] == [i]
            assert a['backend'] == b['backend'] == 'F32(Faer)'
            for key in ['load_attempts', 'misses', 'evictions', 'resident_bytes']:
                assert a['cache'][key] == b['cache'][key]
            assert a['cache']['load_attempts'] == 1 and b['cache']['evictions'] == 0
            for key in ['source_read', 'sha256', 'decode']:
                assert a['profile'][key] == b['profile'][key]
        assert result['dispatch']['lane_calls'] == [6] * 4
        assert result['dispatch']['four_lane_groups'] == 3
        return dict(transport=mode, comparisons=comparisons, states=states,
                    outputs=result['outputs'], dispatch=result['dispatch'], network=result['network'],
                    all_owned_files_removed_before_execution=True, performance_claim=False)
    finally:
        for p in processes:
            if p.poll() is None:
                p.terminate()
        for p in processes:
            try: p.wait(timeout=5)
            except subprocess.TimeoutExpired: p.kill(); p.wait(timeout=5)
        for thread in readers: thread.join(timeout=3)
        for h in handles: h.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binaries', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='new dedicated result directory')
    args = parser.parse_args()
    root = args.output.resolve(); root.mkdir()
    start = time.monotonic()
    results = [run_mode(args.binaries.resolve(), root / mode, mode) for mode in ['persistent', 'quic']]
    failure_checks = [run_mode(args.binaries.resolve(), root / (mode + '-failure'), mode, True) for mode in ['persistent', 'quic']]
    summary = dict(schema='mesh-four-resident-process-check-v1', status='passed',
                   fixture='authored scalar F32; no pretrained model', topology='four independent loopback processes',
                   comparisons=sum(r['comparisons'] for r in results), results=results, failure_checks=failure_checks,
                   harness_wall_seconds=time.monotonic() - start, performance_claim=False)
    (root / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(dict(status=summary['status'], comparisons=summary['comparisons'],
                          harness_wall_seconds=summary['harness_wall_seconds'])))


if __name__ == '__main__': main()
