"""PERF-340 on the ring of 16 at an emulated 1 Gbit/s (4-bit wire): 2 and 3 users writing together as today (a token each, lanes) against drafting together (caps 2/1 and 3/2 gated by certainty; one forced draft
each), each way twice with the order mirrored, in one launch; one user with drafts first and last; a long text joining 2 writers, as today and drafting. The users: the chat, the code and the prose prompts. Reads
scenarios-first.json; writes scenarios.json. Run from the repository root."""
import json
from pathlib import Path

base = Path('.local-lab/qwen36')
first = {s['name']: s for s in json.loads((base / 'scenarios-first.json').read_text(encoding='utf-8'))}
gigabit = {k: first['gigabit'][k] for k in ('link', 'datagram', 'min_datagrams')}
chat, code, prose, long4 = (first[n]['prompt'] for n in ('default-chatcode', 'default-code', 'default-prose', 'default-long'))
prompts = [chat, code, prose]
int4 = dict(wire='int4', **gigabit)

ways = [('base', {}), ('d21', dict(drafts_together=[2, 1])), ('d32', dict(drafts_together=[3, 2])), ('f1', dict(drafts_together=[1, 1], drafts=1))]


def together(users, way, extra, run):
    return dict(name='u%d-%s-%s' % (users, way, run), prompt=prompts[0], others=prompts[1:users], tokens=160, stop=[], time_rounds=True, **int4, **extra)


alone = lambda run: dict(name='u1-%s' % run, prompt=chat, tokens=128, stop=[], time_rounds=True, certainty=True, **int4)
scenarios = [dict(name='warm-up', prompt=chat, tokens=32), alone('a')]
for users in (2, 3):
    scenarios += [together(users, w, e, 'a') for w, e in ways]
    scenarios += [together(users, w, e, 'b') for w, e in reversed(ways)]
join = long4[:2000]
for w, e in (('base', {}), ('d21', dict(drafts_together=[2, 1]))):
    scenarios.append(dict(name='join-%s' % w, prompt=chat, others=[code], join=join, join_after=24, join_tokens=8, tokens=200, stop=[], time_rounds=True, **int4, **e))
scenarios += [alone('b')]
assert len(scenarios) <= 40 and len({s['name'] for s in scenarios}) == len(scenarios), len(scenarios)
(base / 'scenarios.json').write_text(json.dumps(scenarios), encoding='utf-8')
print(len(scenarios), [s['name'] for s in scenarios])
