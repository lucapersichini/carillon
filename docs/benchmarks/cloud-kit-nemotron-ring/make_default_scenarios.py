"""The scenarios of the RE-MEASURE after busy polling became the default (2026-11-22, PERF-219): the same nodes, the same run, the default (busy polling on, no field) against it switched off (`busy_poll` 0), on one-row passes and on guess passes with the states kept
the new way, and the exchange step alone both ways. Run from the repository root: python .local-lab/nemotron-ring/make_default_scenarios.py (keeps the verification run's list as scenarios-verify.json).
One-row passes alternate on and off three times (a drift of the network hits both and shows as a difference between the pairs)."""
import json
from pathlib import Path

base = Path('.local-lab/nemotron-ring')
verify = base / 'scenarios-verify.json'
if not verify.exists():
    verify.write_bytes((base / 'scenarios.json').read_bytes())
prompt = next(s['prompt'] for s in json.loads((base / 'scenarios-first-run.json').read_text()) if s['name'] == 'code-base-f16')
TOKENS = 200
common = dict(prompt=prompt, wire='f16', int='base')
sizes = [64, 5376, 10752]
out = [dict(name='oracle', tokens=TOKENS, **common)]
out.append(dict(name='ping-default', prompt=[1], tokens=1, wire='f16', int='base', ping=dict(bytes=sizes, count=3000)))
out.append(dict(name='ping-off', prompt=[1], tokens=1, wire='f16', int='base', busy_poll=0, ping=dict(bytes=sizes, count=3000)))


def forced(name, rows_, record, **extra):
    return dict(name=name, tokens=TOKENS - 8, force=dict(rows=rows_, record=record), oracle_from='oracle', **common, **extra)


for i in range(3):
    out.append(forced('rows-r1-default-%d' % (i + 1), 1, False))
    out.append(forced('rows-r1-off-%d' % (i + 1), 1, False, busy_poll=0))
for rows_ in (4, 8):
    out.append(forced('rows-r%d-rec-default' % rows_, rows_, True))
    out.append(forced('rows-r%d-rec-off' % rows_, rows_, True, busy_poll=0))
(base / 'scenarios.json').write_text(json.dumps(out))
print(len(out), 'scenarios;', [s['name'] for s in out])
