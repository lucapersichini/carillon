"""The scenarios of the ring run that asks what sets the pace of READING a prompt (PERF-302: the nodes' computing fell 8 percent and a pass took the same time; every node's compute plus its waiting is the same 6.7 s a pass,
the slowest node still waiting 1.5 s: the exchange that does not overlap the computing). On the split node files, 4 vCPU / 16 GiB (AMD EPYC 9R14) nodes, the 4,000-token source file, NO draft head (the question is the model's own reading; the head
is a separate, measured cost).
S: the sums alone with nothing computed between them (`time_sums`), under the emulated 1 Gbit/s: a sum of 1, 2, 4, 32, 256 (a part) and 1,024 rows (a pass) on both wires, the profile of a sum and the sums of a round.
R: reading at an emulated 1 Gbit/s, 4-bit wire: the parts a pass is read in (`read_parts`: 2 is the default, 1 whole, 4, 8), in both orders; the sums' bytes (`halving` off) and the link's window (`window` 256, `ack_every` 32).
F: reading on the cloud's own network (no emulated card; 12.5 Gbit/s at most), 4-bit wire: 2 and 8 parts, the state update by value head on and off in turn (a faster network is where a node's computing should count).
Reads scenarios-first.json; writes scenarios.json. Run from the repository root."""
import json
from pathlib import Path

base = Path('.local-lab/qwen36')
first = {s['name']: s for s in json.loads((base / 'scenarios-first.json').read_text(encoding='utf-8'))}
gigabit = {k: first['gigabit'][k] for k in ('link', 'datagram', 'min_datagrams')}
stop = first['default-long']['stop']
chat = first['default-chatcode']['prompt']
long4 = first['default-long']['prompt']


def one(name, prompt, tokens, **more):
    return dict(name=name, prompt=prompt, tokens=tokens, stop=stop, **more)


int4 = dict(wire='int4', **gigabit)
fast = dict(wire='int4')
scenarios = [one('warm-up', chat, 32, draft=False, **int4), one('s-sums-gigabit', chat, 2, draft=False, time_sums=True, **int4)]


def read(name, **more):
    return one(name, long4, 8, draft=False, **more)


for order, parts in (('a', [2, 1, 4, 8]), ('b', [8, 4, 1, 2])):
    scenarios += [read('r-parts%d-%s' % (p, order), read_parts=p, **int4) for p in parts]
scenarios += [read('r-nohalving', halving=False, **int4), read('r-window256', window=256, ack_every=32, **int4)]
for order, ways in (('a', [('on', {}), ('norows', dict(state_by_head=False))]), ('b', [('norows', dict(state_by_head=False)), ('on', {})])):
    scenarios += [read('f-parts2-%s-%s' % (label, order), read_parts=2, **extra, **fast) for label, extra in ways]
scenarios += [read('f-parts8-on', read_parts=8, **fast), read('f-parts8-norows', read_parts=8, state_by_head=False, **fast)]
assert len(scenarios) <= 40 and len({s['name'] for s in scenarios}) == len(scenarios), len(scenarios)
(base / 'scenarios.json').write_text(json.dumps(scenarios), encoding='utf-8')
print(len(scenarios), [s['name'] for s in scenarios])
