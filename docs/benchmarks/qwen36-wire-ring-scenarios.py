"""The scenarios of the ring run that measures PERF-304 (the 4-bit wire's rounding and packing in one pass, the same bits): the same questions as PERF-302 and PERF-303, so that their numbers are the line to compare with.
S: the sums alone (`time_sums`) under the emulated 1 Gbit/s: PERF-303 had 162, 277, 462, 2,132, 13,773 and 57,523 us for 1, 2, 4, 32, 256 and 1,024 rows on the 4-bit wire.
R: the 4,000-token source file read with no draft head at an emulated 1 Gbit/s, 2 parts a pass (the default; PERF-303: 149 and 148 tokens a second) and 4 parts (153 and 152), both orders.
F: the same on the cloud's own network (PERF-303: 150, 147, 151).
A: writing as the application chooses, drafts on, chat twice, code, prose (PERF-302: 58.8 and 59.8, 55.0, 55.6 tokens a second); and the warm-up's decoding (43.9 without the head at PERF-303).
Reads scenarios-first.json; writes scenarios.json. Run from the repository root."""
import json
from pathlib import Path

base = Path('.local-lab/qwen36')
first = {s['name']: s for s in json.loads((base / 'scenarios-first.json').read_text(encoding='utf-8'))}
gigabit = {k: first['gigabit'][k] for k in ('link', 'datagram', 'min_datagrams')}
stop = first['default-long']['stop']
texts = {'chat': first['default-chatcode']['prompt'], 'code': first['default-code']['prompt'], 'prose': first['default-prose']['prompt']}
long4 = first['default-long']['prompt']


def one(name, prompt, tokens, **more):
    return dict(name=name, prompt=prompt, tokens=tokens, stop=stop, **more)


int4 = dict(wire='int4', **gigabit)
fast = dict(wire='int4')
scenarios = [one('warm-up', texts['chat'], 32, draft=False, **int4), one('s-sums-gigabit', texts['chat'], 2, draft=False, time_sums=True, **int4)]


def read(name, **more):
    return one(name, long4, 8, draft=False, **more)


for order, parts in (('a', [2, 4]), ('b', [4, 2])):
    scenarios += [read('r-parts%d-%s' % (p, order), read_parts=p, **int4) for p in parts]
for order in ('a', 'b'):
    scenarios.append(read('f-parts2-%s' % order, read_parts=2, **fast))
scenarios += [one('a-chat-auto', texts['chat'], 128, time_rounds=True, certainty=True, **int4), one('a-chat-auto-b', texts['chat'], 128, time_rounds=True, certainty=True, **int4)]
scenarios += [one('a-%s-auto' % name, texts[name], 256, time_rounds=True, certainty=True, **int4) for name in ('code', 'prose')]
assert len(scenarios) <= 40 and len({s['name'] for s in scenarios}) == len(scenarios), len(scenarios)
(base / 'scenarios.json').write_text(json.dumps(scenarios), encoding='utf-8')
print(len(scenarios), [s['name'] for s in scenarios])
