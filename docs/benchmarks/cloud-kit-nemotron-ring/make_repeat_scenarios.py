"""The scenarios of the REPEAT of the 4-row comparison of busy polling (2026-11-22, PERF-220: one 4-row scenario came out 14 ms slower with the default): the default (on) against `busy_poll` 0 at 4 rows with the states kept, in the order D O O D D O O D (every
position of the run taken once by each, a drift of the network cancels), and the same at one row. Run from the repository root: python .local-lab/nemotron-ring/make_repeat_scenarios.py (keeps the last list as scenarios-default.json)."""
import json
from pathlib import Path

base = Path('.local-lab/nemotron-ring')
last = base / 'scenarios-default.json'
if not last.exists():
    last.write_bytes((base / 'scenarios.json').read_bytes())
prompt = next(s['prompt'] for s in json.loads((base / 'scenarios-first-run.json').read_text()) if s['name'] == 'code-base-f16')
TOKENS = 200
common = dict(prompt=prompt, wire='f16', int='base')
out = [dict(name='oracle', tokens=TOKENS, **common)]


def forced(name, rows_, record, **extra):
    return dict(name=name, tokens=TOKENS - 8, force=dict(rows=rows_, record=record), oracle_from='oracle', **common, **extra)


for rows_, record, tag in ((4, True, 'rows-r4-rec'), (1, False, 'rows-r1')):
    counts = {'default': 0, 'off': 0}
    for mode in 'DOODDOOD':
        key = 'default' if mode == 'D' else 'off'
        counts[key] += 1
        out.append(forced('%s-%s-%d' % (tag, key, counts[key]), rows_, record, **({} if mode == 'D' else dict(busy_poll=0))))
(base / 'scenarios.json').write_text(json.dumps(out))
print(len(out), 'scenarios;', [s['name'] for s in out])
