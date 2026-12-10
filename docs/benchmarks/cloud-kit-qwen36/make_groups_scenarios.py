"""The scenarios of the ring run that compares the exchange in groups of four with the butterfly (PERF-258): the same prompts as the first ring run, everything on, the two ways in the order A B B A so that a drift of the
network weighs on both. Reads the prompts from the first run's scenarios (kept as scenarios-first.json) and writes scenarios.json. Run from the repository root."""
import json
from pathlib import Path

base = Path('.local-lab/qwen36')
first = base / 'scenarios-first.json'
if not first.exists():
    first.write_bytes((base / 'scenarios.json').read_bytes())
by_name = {s['name']: s for s in json.loads(first.read_text(encoding='utf-8'))}
gigabit = {k: by_name['gigabit'][k] for k in ('link', 'datagram', 'min_datagrams')}


def one(name, prompt_of, radix, **more):
    source = by_name[prompt_of]
    return dict(name=name, prompt=source['prompt'], tokens=source['tokens'], stop=source['stop'], radix=radix, **more)


scenarios = [one('warm-up', 'default-chatcode', 2)]
for prompt, order in (('default-chatcode', (2, 4, 4, 2)), ('default-code', (4, 2, 2, 4)), ('default-chatsky', (2, 4, 4, 2))):
    short = prompt.split('-', 1)[1]
    scenarios += [one('%s-r%d-%d' % (short, radix, i), prompt, radix) for i, radix in enumerate(order)]
scenarios += [one('long-r%d' % radix, 'default-long', radix) for radix in (2, 4)]
scenarios += [one('gigabit-r%d-%d' % (radix, i), 'default-chatcode', radix, **gigabit) for i, radix in enumerate((2, 4, 4, 2))]
scenarios += [one('threads4-r%d' % radix, 'default-chatcode', radix, threads=4) for radix in (2, 4)]
(base / 'scenarios.json').write_text(json.dumps(scenarios), encoding='utf-8')
print(len(scenarios), [s['name'] for s in scenarios])
