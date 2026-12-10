"""The scenarios of the ROWS EXPERIMENT (2026-11-22, PERF-217 follow-up, the owner's "also measure just AVX to see whether it goes up"): what a row of a pass costs on the real ring, by kernel (AVX2 against AVX-512 VNNI), by rows a pass (1 to 8),
with and without the Mamba-2 states kept for a rollback, and by datagram size. Run from the repository root: python .local-lab/nemotron-ring/make_rows_scenarios.py (keeps the first run's list as scenarios-first-run.json).

Every scenario is the same 300-token code prompt on the base integer stack and the FP16 wire. The first one ("oracle", the AVX2 kernel: the one the first run used) makes the continuation; every other scenario carries `rows` rows a pass (the last token and the next
tokens of that continuation, which are the model's own, so every guess is right and no pass is taken back) and so measures the pass of that many rows. The two kernels alternate for every row count (a drift of the network or of the machines hits both).
Every scenario records which kernel really ran (the AVX-512 one is used only after its start-up check) and how many guesses were not the model's own (a wrong kernel shows there)."""
import json
from pathlib import Path

base = Path('.local-lab/nemotron-ring')
first = base / 'scenarios-first-run.json'
if not first.exists():
    first.write_bytes((base / 'scenarios.json').read_bytes())
old = json.loads(first.read_text())
prompt = next(s['prompt'] for s in old if s['name'] == 'code-base-f16')
TOKENS = 200
common = dict(prompt=prompt, wire='f16', int='base')
out = [dict(name='oracle', tokens=TOKENS, kernel='avx2', **common)]


def forced(name, kernel, rows, record, datagram=None):
    s = dict(name=name, tokens=TOKENS - 8, kernel=kernel, force=dict(rows=rows, record=record), oracle_from='oracle', **common)
    if datagram:
        s['datagram'] = datagram
    return s


for rows in (1, 2, 3, 4, 6, 8):
    for kernel in ('avx2', 'vnni'):
        out.append(forced('rows-%s-r%d' % (kernel, rows), kernel, rows, False))
for rows in (2, 4, 8):
    for kernel in ('avx2', 'vnni'):
        out.append(forced('rows-%s-r%d-rec' % (kernel, rows), kernel, rows, True))
for rows in (1, 4):
    for datagram in (1400, 30000):
        out.append(forced('dgram-%d-r%d' % (datagram, rows), 'vnni', rows, False, datagram))
for kernel in ('avx2', 'vnni'):
    out.append(forced('rows-%s-r1-again' % kernel, kernel, 1, False))
(base / 'scenarios.json').write_text(json.dumps(out))
print(len(out), 'scenarios;', [s['name'] for s in out])
