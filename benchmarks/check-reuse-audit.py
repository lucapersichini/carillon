"""Exercise a trusted local audit binary with authored files only. No downloads.

Creates OUTPUT as a new directory; retains fixtures, results and expected failures.
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import struct
import subprocess
import time


def bundle(path, shapes, dtype, unique):
    header, raw = {}, bytearray()
    index = 1
    for name, rows, cols in shapes:
        start = len(raw)
        if unique:
            values = range(index, index + rows * cols)
            raw.extend(struct.pack('<' + 'f' * (rows * cols), *values))
        elif dtype == 'F32':
            raw.extend(struct.pack('<f', 0.125) * (rows * cols))
        else:
            raw.extend(struct.pack('<H', 0x3e00) * (rows * cols))
        index += rows * cols
        header[name] = dict(dtype=dtype, shape=[rows, cols], data_offsets=[start, len(raw)])
    encoded = json.dumps(header, separators=(',', ':')).encode()
    encoded += b' ' * (-len(encoded) % 8)
    data = struct.pack('<Q', len(encoded)) + encoded + raw
    path.write_bytes(data)
    return dict(sha256=hashlib.sha256(data).hexdigest(), names=[s[0] for s in shapes])


def fixture(root, dtype, unique, declared):
    root.mkdir()
    router = bundle(root / 'router.safetensors', [('router', declared, 256)], dtype, False)
    experts = {}
    for expert in range(2):
        experts[str(expert)] = bundle(root / f'expert-{expert}.safetensors',
                                     [('gate', 512, 256), ('up', 512, 256), ('down', 256, 512)],
                                     dtype, unique)
    (root / 'catalog.json').write_text(json.dumps(dict(
        format='mesh-gated-catalog-v1', model='authored-reuse-audit', revision='1',
        normalization='full-softmax', input_size=256, hidden_size=512,
        total_experts=declared, top_k=1, router=router, experts=experts)), encoding='utf-8')


def invoke(binary, root, count):
    clock = time.perf_counter()
    result = subprocess.run([str(binary), str(root), str(count)], capture_output=True,
                            text=True, timeout=30, check=False)
    return result, time.perf_counter() - clock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    binary = args.binary.resolve(strict=True)
    out = args.output.resolve()
    out.mkdir(exist_ok=False)
    cases = []
    for label, dtype, unique, declared in [('repeat-f32', 'F32', False, 4),
                                          ('unique-f32', 'F32', True, 2),
                                          ('repeat-bf16', 'BF16', False, 4)]:
        root = out / label
        fixture(root, dtype, unique, declared)
        before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()}
        run, elapsed = invoke(binary, root, 2)
        if run.returncode:
            (out / f'{label}-unexpected-error.txt').write_text(run.stderr)
            raise RuntimeError('audit unexpectedly failed; private error retained')
        data = json.loads(run.stdout)
        assert data['audited_experts'] == data['materialized_experts'] == 2
        assert data['all_materialized_audited']
        assert data['complete_model_coverage'] == (declared == 2)
        for expert in data['experts']:
            assert expert['decoded_bytes'] == 1572864
            assert expert['rows'] == 1280 and expert['blocks'] == 12288
            assert expert['coefficients'] == 393216 and expert['zero_blocks'] == 0
            assert expert['storage_unique_rows'] == (1280 if unique else 2)
            assert expert['operation_unique_rows'] == (1280 if unique else 2)
            assert expert['storage_unique_blocks'] == (12288 if unique else 1)
            assert expert['operation_unique_blocks'] == (12288 if unique else 24)
            assert expert['scalar_groups'] == (393216 if unique else 1280)
        assert before == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()}
        cases.append(dict(case=label, authored=True, source_dtype=dtype,
                          process_wall_seconds=elapsed, result=data))
    prefix, _ = invoke(binary, out / 'repeat-f32', 1)
    partial = json.loads(prefix.stdout)
    assert partial['audited_experts'] == 1 and not partial['all_materialized_audited']
    assert not partial['complete_model_coverage']
    failures = []
    for count in [0, 4097]:
        run, elapsed = invoke(binary, out / 'repeat-f32', count)
        assert run.returncode and not run.stdout
        failures.append(dict(case=f'count-{count}', exit_code=run.returncode,
                             process_wall_seconds=elapsed, stdout_empty=True))
    root = out / 'repeat-f32'
    path = root / 'expert-0.safetensors'
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(data)
    run, elapsed = invoke(binary, root, 1)
    assert run.returncode and not run.stdout and 'SHA256' in run.stderr
    failures.append(dict(case='corrupted-bundle', exit_code=run.returncode,
                         process_wall_seconds=elapsed, stdout_empty=True, checksum_rejected=True))
    report = dict(schema='mesh-authored-reuse-audit-validation-v1', os=platform.system().lower(),
                  pretrained_weights=False, network=False, cases=cases,
                  bounded_prefix=partial, expected_failures=failures,
                  binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                  harness_sha256=hashlib.sha256(Path(__file__).read_text().encode()).hexdigest())
    (out / 'results.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(cases=len(cases), audited_experts=6, prefix_experts=1,
                          expected_failures=len(failures), passed=True)))


if __name__ == '__main__':
    main()
