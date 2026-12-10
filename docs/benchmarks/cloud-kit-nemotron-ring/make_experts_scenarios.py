"""The scenarios of the CLOUD CHECK of the two compute levers of PERF-222 and PERF-223 (2026-11-22): the experts of a layer on two threads (`expert_parallel` 1 against 2) at 1, 2, 4 and 8 rows, and the integer kernel's inputs at a time (`chunk` 4, what the cloud's AVX-512 nodes
had, against 2, what the CPUs with 16 registers take) at 1 and 4 rows. Each pair in the order A B B A (a drift of the network or of the machines cancels). From 2 rows the states are kept (the new cheap way), as in a pass of guesses. Run from the repository root:
python .local-lab/nemotron-ring/make_experts_scenarios.py (keeps the last list as scenarios-repeat.json)."""
import json
from pathlib import Path

base = Path('.local-lab/nemotron-ring')
last = base / 'scenarios-repeat.json'
if not last.exists():
    last.write_bytes((base / 'scenarios.json').read_bytes())
prompt = next(s['prompt'] for s in json.loads((base / 'scenarios-first-run.json').read_text()) if s['name'] == 'code-base-f16')
TOKENS = 200
common = dict(prompt=prompt, wire='f16', int='base')
out = [dict(name='oracle', tokens=TOKENS, **common)]


def forced(name, rows_, **extra):
    return dict(name=name, tokens=TOKENS - 8, force=dict(rows=rows_, record=rows_ >= 2), oracle_from='oracle', **common, **extra)


for rows_ in (1, 2, 4, 8):
    counts = {1: 0, 2: 0}
    for mode in (1, 2, 2, 1):
        counts[mode] += 1
        out.append(forced('rows-r%d-ep%d-%d' % (rows_, mode, counts[mode]), rows_, expert_parallel=mode))
for rows_ in (1, 4):
    counts = {4: 0, 2: 0}
    for mode in (4, 2, 2, 4):
        counts[mode] += 1
        out.append(forced('rows-r%d-chunk%d-%d' % (rows_, mode, counts[mode]), rows_, chunk=mode))
(base / 'scenarios.json').write_text(json.dumps(out))
print(len(out), 'scenarios;', [s['name'] for s in out])
