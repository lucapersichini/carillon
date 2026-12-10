"""PERF-314: several users writing at once on the ring of 16 at an emulated 1 Gbit/s (4-bit wire): 2, 4 and 8 users, their rows a part each ("rows"), in two parts and in one part (grouped: the weights read once for
several rows), each way twice, the order mirrored; one user alone (drafts as the application chooses) before and after for the chat and the code prompt, whose streams the first two users of every scenario must
write. The other users' prompts are the chat, the code, the prose and five slices of 200 tokens of the 4,000-token source file. 128 tokens each, no stop. Reads scenarios-first.json; writes scenarios.json. Run from
the repository root."""
import json
from pathlib import Path

base = Path('.local-lab/qwen36')
first = {s['name']: s for s in json.loads((base / 'scenarios-first.json').read_text(encoding='utf-8'))}
gigabit = {k: first['gigabit'][k] for k in ('link', 'datagram', 'min_datagrams')}
chat, code, prose, long4 = (first[n]['prompt'] for n in ('default-chatcode', 'default-code', 'default-prose', 'default-long'))
prompts = [chat, code, prose] + [long4[at:at + 200] for at in (0, 700, 1400, 2100, 2800)]
int4 = dict(wire='int4', **gigabit)
tokens = 128


def alone(name, prompt):
    return dict(name=name, prompt=prompt, tokens=tokens, stop=[], time_rounds=True, certainty=True, **int4)


def together(users, parts, run):
    s = dict(name='u%d-%s-%s' % (users, 'rows' if parts is None else 'p%d' % parts, run), prompt=prompts[0], others=prompts[1:users], tokens=tokens, stop=[], time_rounds=True, **int4)
    if parts is not None:
        s['together_parts'] = parts
    return s


ways = [(2, None), (2, 1), (4, None), (4, 2), (4, 1), (8, None), (8, 2), (8, 1)]
scenarios = [dict(name='warm-up', prompt=chat, tokens=32)]
scenarios += [alone('u1-chat-a', chat), alone('u1-code-a', code)]
scenarios += [together(u, p, 'a') for u, p in ways]
scenarios += [together(u, p, 'b') for u, p in reversed(ways)]
scenarios += [alone('u1-chat-b', chat)]
assert len(scenarios) <= 40 and len({s['name'] for s in scenarios}) == len(scenarios), len(scenarios)
(base / 'scenarios.json').write_text(json.dumps(scenarios), encoding='utf-8')
print(len(scenarios), [s['name'] for s in scenarios])
