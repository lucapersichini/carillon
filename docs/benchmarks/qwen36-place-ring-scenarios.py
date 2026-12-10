"""PERF-309: are some machines' experts slow because of where the system puts the threads (PERF-308), and does keeping each role on a processor of its own prevent it? The same drafted chat many times in turn, the
roles left to the system ("free") and each on its own processor ("pin"), and the 4,000-token source file read in 4 parts (where PERF-305 saw the two groups) in turn too; every result says where each role ran,
and the network's interrupts by processor. Reads scenarios-first.json; writes scenarios.json. Run from the repository root."""
import json
from pathlib import Path

base = Path('.local-lab/qwen36')
first = {s['name']: s for s in json.loads((base / 'scenarios-first.json').read_text(encoding='utf-8'))}
gigabit = {k: first['gigabit'][k] for k in ('link', 'datagram', 'min_datagrams')}
stop = first['default-long']['stop']
texts = {'chat': first['default-chatcode']['prompt'], 'code': first['default-code']['prompt']}
long4 = first['default-long']['prompt']
int4 = dict(wire='int4', **gigabit)


def one(name, prompt, tokens, **more):
    return dict(name=name, prompt=prompt, tokens=tokens, stop=stop, **more)


scenarios = [one('warm-up', texts['chat'], 32)]
for i, way in enumerate(['free', 'pin', 'pin', 'free', 'free', 'pin', 'pin', 'free']):
    scenarios.append(one('a-chat-%s-%d' % (way, i), texts['chat'], 128, pin=way == 'pin', time_rounds=True, certainty=True, **int4))
for i, way in enumerate(['free', 'pin', 'pin', 'free']):
    scenarios.append(one('r-parts4-%s-%d' % (way, i), long4, 64, pin=way == 'pin', draft=False, read_parts=4, **int4))
for i, way in enumerate(['pin', 'free']):
    scenarios.append(one('a-code-%s-%d' % (way, i), texts['code'], 256, pin=way == 'pin', time_rounds=True, certainty=True, **int4))
assert len(scenarios) <= 40 and len({s['name'] for s in scenarios}) == len(scenarios), len(scenarios)
(base / 'scenarios.json').write_text(json.dumps(scenarios), encoding='utf-8')
print(len(scenarios), [s['name'] for s in scenarios])
