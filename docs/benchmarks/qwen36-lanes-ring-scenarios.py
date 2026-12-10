"""PERF-321: lanes on the ring of 16 at an emulated 1 Gbit/s (4-bit wire), each way twice with the order mirrored, in one launch: one user with drafts; 2 and 4 users as now and by lanes; 8 users as now, by
lanes and by lanes with the threads waiting turning; 16 users (96 tokens) a row a part as now and by lanes, rows in two parts with sums by shares, and in four parts with shares by lanes. Reads
scenarios-first.json; writes scenarios.json. Run from the repository root."""
import json
from pathlib import Path

base = Path('.local-lab/qwen36')
first = {s['name']: s for s in json.loads((base / 'scenarios-first.json').read_text(encoding='utf-8'))}
gigabit = {k: first['gigabit'][k] for k in ('link', 'datagram', 'min_datagrams')}
chat, code, prose, long4 = (first[n]['prompt'] for n in ('default-chatcode', 'default-code', 'default-prose', 'default-long'))
prompts = [chat, code, prose] + [long4[at:at + 200] for at in range(0, 2600, 200)]
int4 = dict(wire='int4', **gigabit)


def together(users, way, extra, run):
    return dict(name='u%d-%s-%s' % (users, way, run), prompt=prompts[0], others=prompts[1:users], tokens=96 if users == 16 else 128, stop=[], time_rounds=True, **int4, **extra)


alone = lambda run: dict(name='u1-base-%s' % run, prompt=chat, tokens=128, stop=[], time_rounds=True, **int4)
lanes = dict(lanes=True)
groups = {2: [('base', {}), ('lanes', lanes)], 4: [('base', {}), ('lanes', lanes)], 8: [('base', {}), ('lanes', lanes), ('laneshot', dict(lanes=True, hot_handoff=True))],
          16: [('base', {}), ('lanes', lanes), ('p2s', dict(together_parts=2, scatter=True)), ('p4slanes', dict(together_parts=4, scatter=True, lanes=True))]}
scenarios = [dict(name='warm-up', prompt=chat, tokens=32), alone('a')]
for users in (8, 4, 2, 16):
    scenarios += [together(users, w, e, 'a') for w, e in groups[users]]
    scenarios += [together(users, w, e, 'b') for w, e in reversed(groups[users])]
scenarios += [alone('b')]
assert len(scenarios) <= 40 and len({s['name'] for s in scenarios}) == len(scenarios), len(scenarios)
(base / 'scenarios.json').write_text(json.dumps(scenarios), encoding='utf-8')
print(len(scenarios), [s['name'] for s in scenarios])
