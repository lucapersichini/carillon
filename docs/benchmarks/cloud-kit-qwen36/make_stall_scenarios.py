"""The scenarios of the ring run that hunts the stall of PERF-259 with the system's loss counters recorded: the program's defaults everywhere; five blocks of one long prompt (4,000 tokens, which preceded the last stall)
and seven short ones (33 tokens, the shape that stalled). Reads the prompts from the first run's scenarios (kept as scenarios-first.json) and writes scenarios.json. Run from the repository root."""
import json
from pathlib import Path

base = Path('.local-lab/qwen36')
first = base / 'scenarios-first.json'
if not first.exists():
    first.write_bytes((base / 'scenarios.json').read_bytes())
by_name = {s['name']: s for s in json.loads(first.read_text(encoding='utf-8'))}


def one(name, prompt_of, tokens):
    source = by_name[prompt_of]
    return dict(name=name, prompt=source['prompt'], tokens=tokens, stop=source['stop'])


scenarios = []
for block in range(5):
    scenarios.append(one('long-%d' % block, 'default-long', 32))
    scenarios += [one('short-%d-%d' % (block, i), 'default-chatcode', 64) for i in range(7)]
(base / 'scenarios.json').write_text(json.dumps(scenarios), encoding='utf-8')
print(len(scenarios), [s['name'] for s in scenarios][:9], '...')
