"""The scenarios of the VERIFICATION run of the two levers the owner asked to try (2026-11-22, "try both"): the Mamba-2 states of a rollback kept as one copy and the rows made again (PERF-219), and the exchange step: its floor by message size
and by partner (`ping`), busy polling of the link sockets (Linux SO_BUSY_POLL), the datagram payload just under the MTU. Run from the repository root: python .local-lab/nemotron-ring/make_verify_scenarios.py (keeps the rows experiment's list as scenarios-rows.json).

Each lever is switched on and off in the same run on the same nodes: busy polling (`busy_poll` 0 / 50), the rollback (`rollback` copy = the way before PERF-219, replay = the new one), and both on together (`rows-r4-rec-busy50`, `rows-r8-rec-busy50`).
The same 300-token code prompt on the base integer stack and the FP16 wire, the CPU's best kernel. The first scenario ("oracle") makes the continuation; the forced-row scenarios carry R rows a pass of its tokens (every guess is the model's own) as in PERF-218, so
they compare with its numbers (no states kept: pass 17.7 / 31.5 / 50.5 / 87.9 ms at 1 / 2 / 4 / 8 rows; states kept: +7.5 / +10.1 / +19.5 ms at 2 / 4 / 8). Busy polling alternates off and on for the same rows (a drift hits both)."""
import json
from pathlib import Path

base = Path('.local-lab/nemotron-ring')
rows = base / 'scenarios-rows.json'
if not rows.exists():
    rows.write_bytes((base / 'scenarios.json').read_bytes())
prompt = next(s['prompt'] for s in json.loads((base / 'scenarios-first-run.json').read_text()) if s['name'] == 'code-base-f16')
TOKENS = 200
common = dict(prompt=prompt, wire='f16', int='base')
sizes = [64, 1344, 5376, 8192, 10752]
out = [dict(name='oracle', tokens=TOKENS, **common)]
out.append(dict(name='ping-floor', prompt=[1], tokens=1, wire='f16', int='base', ping=dict(bytes=sizes, count=3000)))
out.append(dict(name='ping-busy50', prompt=[1], tokens=1, wire='f16', int='base', busy_poll=50, ping=dict(bytes=sizes, count=3000)))
out.append(dict(name='ping-busy200', prompt=[1], tokens=1, wire='f16', int='base', busy_poll=200, ping=dict(bytes=sizes, count=3000)))


def forced(name, rows_, record, **extra):
    return dict(name=name, tokens=TOKENS - 8, force=dict(rows=rows_, record=record), oracle_from='oracle', **common, **extra)


for rows_ in (1, 4):
    for busy in (0, 50):
        out.append(forced('rows-r%d-busy%d' % (rows_, busy), rows_, False, busy_poll=busy))
for rows_ in (2, 4, 8):
    out.append(forced('rows-r%d' % rows_, rows_, False))
    out.append(forced('rows-r%d-rec-copy' % rows_, rows_, True, rollback='copy'))
    out.append(forced('rows-r%d-rec' % rows_, rows_, True))
for rows_ in (4, 8):
    out.append(forced('rows-r%d-rec-busy50' % rows_, rows_, True, busy_poll=50))
for rows_ in (4, 8):
    out.append(forced('dgram-8896-r%d' % rows_, rows_, False, datagram=8896))
for busy in (0, 50):
    out.append(forced('rows-r1-busy%d-again' % busy, 1, False, busy_poll=busy))
(base / 'scenarios.json').write_text(json.dumps(out))
print(len(out), 'scenarios;', [s['name'] for s in out])
