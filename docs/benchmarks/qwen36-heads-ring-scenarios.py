"""PERF-342 on the ring of 16 at an emulated 1 Gbit/s (4-bit wire), after an independent review of PERF-340/341. The rounds are timed once, in the first one-user scenario (the choices hold for the rest); the
scenarios of several users say their sums in flight outright. 2 users: a token each, drafting by default (two drafts each, lanes, the heads a step at a time together), the same with the heads one after the other,
three drafts each, and without lanes (the bridge to PERF-340); 3 users: a token each, one and two drafts each, each with the heads together and in turn; every way twice with the order mirrored. 2 users a token each
as a ring writes where its start chose no flight; beyond a split attention's length (lowered to 64 positions); on text the head drafts badly (the prompts' tokens reversed); a text of 640 tokens joining two writers
that write long enough to outlast it. One user first and last. Reads scenarios-first.json; writes scenarios.json. Run from the repository root."""
import json
from pathlib import Path

base = Path('.local-lab/qwen36')
first = {s['name']: s for s in json.loads((base / 'scenarios-first.json').read_text(encoding='utf-8'))}
gigabit = {k: first['gigabit'][k] for k in ('link', 'datagram', 'min_datagrams')}
chat, code, prose, long4 = (first[n]['prompt'] for n in ('default-chatcode', 'default-code', 'default-prose', 'default-long'))
int4 = dict(wire='int4', **gigabit)

plain = dict(drafts_together=[0, 0])
d21l = dict(drafts_together=[2, 1])
d21h = dict(drafts_together=[2, 1], heads_together=False)
d32l = dict(drafts_together=[3, 2])
d32h = dict(drafts_together=[3, 2], heads_together=False)
d21 = dict(drafts_together=[2, 1], lanes=False)


def together(name, users, extra, prompts=(chat, code, prose), tokens=160, **more):
    return {**dict(name=name, prompt=prompts[0], others=list(prompts[1:users]), tokens=tokens, stop=[], overlap=True, **int4), **extra, **more}


alone = lambda name, **more: dict(name=name, prompt=chat, tokens=128, stop=[], certainty=True, **int4, **more)
scenarios = [dict(name='warm-up', prompt=chat, tokens=32), alone('u1-a', time_rounds=True)]
for users, ways in ((2, [('base', plain), ('d21l', d21l), ('d21h', d21h), ('d32l', d32l), ('d21', d21)]), (3, [('base', plain), ('d21l', d21l), ('d21h', d21h), ('d32l', d32l), ('d32h', d32h)])):
    scenarios += [together('u%d-%s-a' % (users, w), users, e) for w, e in ways]
    scenarios += [together('u%d-%s-b' % (users, w), users, e) for w, e in reversed(ways)]
scenarios += [together('u2-noflight-base', 2, plain, overlap=False)]
scenarios += [together('u2-split-%s' % w, 2, e, split_from=64) for w, e in (('base', plain), ('d21l', d21l))]
hard = (list(reversed(prose)), list(reversed(code)))
scenarios += [together('u2-hard-%s' % w, 2, e, prompts=hard) for w, e in (('base', plain), ('d21l', d21l))]
scenarios += [dict(name='join-%s' % w, prompt=chat, others=[code], join=long4[:640], join_after=24, join_tokens=8, tokens=900, stop=[], overlap=True, **int4, **e) for w, e in (('base', plain), ('d21l', d21l))]
scenarios += [alone('u1-b')]
assert len(scenarios) <= 40 and len({s['name'] for s in scenarios}) == len(scenarios), len(scenarios)
(base / 'scenarios.json').write_text(json.dumps(scenarios), encoding='utf-8')
print(len(scenarios), [s['name'] for s in scenarios])
