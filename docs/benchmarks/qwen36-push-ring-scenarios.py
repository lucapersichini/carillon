"""PERF-317: writing with several users on the ring of 16 at an emulated 1 Gbit/s (4-bit wire), the changes of PERF-315 and PERF-316 each against the way before, in one launch, each way twice with the order
mirrored. One user (drafts as the application chooses): the chat as until PERF-315 ("old": every part waits at a full attention), as now ("new") and with the threads waiting turning ("hot"); the code once.
8 users: rows a part as until PERF-315 ("old": also the draft head reading as they come), as now, turning; rows in two parts, in two parts with the sums by shares, the same turning, and one part with shares.
4 users: new, turning, two parts and one part with shares. 16 users (96 tokens): new, two and four parts with shares. The users' prompts: the chat, the code, the prose and slices of 200 tokens of the
4,000-token source file. Reads scenarios-first.json; writes scenarios.json. Run from the repository root."""
import json
from pathlib import Path

base = Path('.local-lab/qwen36')
first = {s['name']: s for s in json.loads((base / 'scenarios-first.json').read_text(encoding='utf-8'))}
gigabit = {k: first['gigabit'][k] for k in ('link', 'datagram', 'min_datagrams')}
chat, code, prose, long4 = (first[n]['prompt'] for n in ('default-chatcode', 'default-code', 'default-prose', 'default-long'))
prompts = [chat, code, prose] + [long4[at:at + 200] for at in range(0, 2600, 200)]
assert len(prompts) == 16 and all(len(p) > 20 for p in prompts)
int4 = dict(wire='int4', **gigabit)
old = dict(wait_at_full=True, defer_drafting=False)


def alone(name, prompt, extra):
    return dict(name=name, prompt=prompt, tokens=128, stop=[], time_rounds=True, **int4, **extra)


def together(users, way, extra, run):
    return dict(name='u%d-%s-%s' % (users, way, run), prompt=prompts[0], others=prompts[1:users], tokens=96 if users == 16 else 128, stop=[], time_rounds=True, **int4, **extra)


singles = [('old', dict(wait_at_full=True)), ('new', {}), ('hot', dict(hot_handoff=True))]
shares = lambda parts, **more: dict(together_parts=parts, scatter=True, **more)
groups = {
    8: [('old', old), ('new', {}), ('hot', dict(hot_handoff=True)), ('p2', dict(together_parts=2)), ('p2s', shares(2)), ('p2sh', shares(2, hot_handoff=True)), ('p1s', shares(1))],
    4: [('new', {}), ('hot', dict(hot_handoff=True)), ('p2s', shares(2)), ('p1s', shares(1))],
    16: [('new', {}), ('p2s', shares(2)), ('p4s', shares(4))],
}
scenarios = [dict(name='warm-up', prompt=chat, tokens=32)]
scenarios += [alone('u1-%s-a' % way, chat, extra) for way, extra in singles] + [alone('u1-code-a', code, {})]
for users in (8, 4, 16):
    scenarios += [together(users, way, extra, 'a') for way, extra in groups[users]]
    scenarios += [together(users, way, extra, 'b') for way, extra in reversed(groups[users])]
scenarios += [alone('u1-%s-b' % way, chat, extra) for way, extra in reversed(singles)]
assert len(scenarios) <= 40 and len({s['name'] for s in scenarios}) == len(scenarios), len(scenarios)
(base / 'scenarios.json').write_text(json.dumps(scenarios), encoding='utf-8')
print(len(scenarios), [s['name'] for s in scenarios])
