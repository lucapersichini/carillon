"""PERF-323: sums by shares in flight on the ring of 16 at an emulated 1 Gbit/s (4-bit wire), lanes on, each way twice with the order mirrored: 4 users: a row a part in groups of four ("lanes"), two parts
and a row a part by shares; 8 users: lanes, two parts, four parts and a row a part by shares; 16 users (96 tokens): lanes, four parts, eight parts and a row a part by shares; one user with drafts before and
after. Reads scenarios-first.json; writes scenarios.json. Run from the repository root."""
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
parts = lambda p: dict(together_parts=p, scatter=True)
rows = dict(scatter=True)
groups = {4: [('lanes', {}), ('s2', parts(2)), ('s4', rows)], 8: [('lanes', {}), ('s2', parts(2)), ('s4', parts(4)), ('s8', rows)], 16: [('lanes', {}), ('s4', parts(4)), ('s8', parts(8)), ('s16', rows)]}
scenarios = [dict(name='warm-up', prompt=chat, tokens=32), alone('a')]
for users in (8, 4, 16):
    scenarios += [together(users, w, e, 'a') for w, e in groups[users]]
    scenarios += [together(users, w, e, 'b') for w, e in reversed(groups[users])]
scenarios += [alone('b')]
assert len(scenarios) <= 40 and len({s['name'] for s in scenarios}) == len(scenarios), len(scenarios)
(base / 'scenarios.json').write_text(json.dumps(scenarios), encoding='utf-8')
print(len(scenarios), [s['name'] for s in scenarios])
