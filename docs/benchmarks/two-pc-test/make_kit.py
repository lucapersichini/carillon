"""Completes the folder of the two-PC test (README.md) and zips it. python make_kit.py KIT_DIR [--zip FILE]

KIT_DIR already holds stand-in-model/ (qwen36-standin.py), linux/ (qwen-ring-node and qwen36-node-read, static) and windows/ (the same two, .exe). Written here: the scripts with the line ends each system wants, the
scenarios (seeded random token ids: the fake model's answers mean nothing) and, unless there is one, a random secret for the two PCs (never committed).
"""

import argparse
import json
import pathlib
import random
import secrets
import zipfile

NEEDED = ['stand-in-model/config.json', 'stand-in-model/model.safetensors', 'linux/qwen-ring-node', 'linux/qwen36-node-read', 'windows/qwen-ring-node.exe', 'windows/qwen36-node-read.exe']


def scenarios():
    random.seed(11)
    ids = lambda n: [random.randrange(4096) for _ in range(n)]
    # int4: the wire a 1 Gbit/s ring takes; the sums alone are timed on both wires anyway
    return [dict(name='sums', prompt=ids(32), tokens=4, wire='int4', time_sums=True),
            dict(name='writing', prompt=ids(64), tokens=64, wire='int4'),
            dict(name='reading', prompt=ids(2048), tokens=8, wire='int4')]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('kit')
    p.add_argument('--zip')
    a = p.parse_args()
    kit, here = pathlib.Path(a.kit), pathlib.Path(__file__).parent
    missing = [n for n in NEEDED if not (kit / n).is_file()]
    if missing:
        raise SystemExit('missing in the kit: ' + ', '.join(missing))
    for name, end in (('trial.sh', '\n'), ('trial.cmd', '\r\n')):
        text = (here / name).read_text(encoding='utf-8').replace('\r\n', '\n')
        (kit / name).write_bytes(text.replace('\n', end).encode('utf-8'))
    sums, *ring = scenarios()
    (kit / 'scenarios-ring.json').write_text(json.dumps(ring), encoding='utf-8')
    (kit / 'scenarios-sums.json').write_text(json.dumps([sums]), encoding='utf-8')
    (kit / 'scenarios.json').unlink(missing_ok=True)
    if not (kit / 'secret.txt').exists():
        (kit / 'secret.txt').write_text(secrets.token_hex(32), encoding='ascii')
    if a.zip:
        # stored, not compressed: the fake model's random weights do not compress
        with zipfile.ZipFile(a.zip, 'w', zipfile.ZIP_STORED) as z:
            for f in sorted(kit.rglob('*')):
                if f.is_file() and 'results' not in f.parts:
                    z.write(f, pathlib.Path('two-pc-trial') / f.relative_to(kit))
        print('zipped', a.zip, pathlib.Path(a.zip).stat().st_size, 'bytes')
    print('kit ready')


if __name__ == '__main__':
    main()
