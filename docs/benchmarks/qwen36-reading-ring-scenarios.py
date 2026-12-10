"""The scenarios of the ring run that confirms the reading work of PERF-297 (the draft head's window, 8,192 now), PERF-299 (the head reads rows it will not draft from for their keys and values), PERF-300 (the head's input
matrix in sixteenths among the nodes) and PERF-301 (the linear layers' state update by value head), on the split node files with the draft head, 4 vCPU / 16 GiB (AMD EPYC 9R14) nodes. Drafts are always on (the owner: only drafts-on speeds);
the reading with no head is ONLY the reference of what the head still costs a prompt's reading.
A: an emulated 1 Gbit/s, 4-bit wire, chat, code and prose as the application chooses by itself: the writing speed against PERF-298's 58.1 and 59.2, 56.8 and 54.3 tokens a second.
R: a 4,000-token prompt of a source file (tokens a second of the prompt): everything on; the head's input matrix whole (`split_join` false); the state update row by row (`state_by_head` false); both; each in the other order too;
   and the reading with no head. PERF-298 read it with the head at 135 tokens a second and without at 149.
L: 16,000 tokens (the 4,000 four times): everything on (the head's window is 8,192 now: is the repeated text of 4,000 still copied, 3.97 tokens a round with all of it read against 1.81 with a window of 2,048), both
   switches off, and the reading with no head.
Reads scenarios-first.json; writes scenarios.json. Run from the repository root."""
import json
from pathlib import Path

base = Path('.local-lab/qwen36')
first = {s['name']: s for s in json.loads((base / 'scenarios-first.json').read_text(encoding='utf-8'))}
gigabit = {k: first['gigabit'][k] for k in ('link', 'datagram', 'min_datagrams')}
stop = first['default-long']['stop']
texts = {'chat': first['default-chatcode']['prompt'], 'code': first['default-code']['prompt'], 'prose': first['default-prose']['prompt']}
long4 = first['default-long']['prompt']
long16 = long4 * 4


def one(name, prompt, tokens=128, **more):
    return dict(name=name, prompt=prompt, tokens=tokens, stop=stop, **more)


int4 = dict(wire='int4', **gigabit)
scenarios = [one('warm-up', texts['chat'], 32)]
scenarios += [one('a-chat-auto', texts['chat'], 128, time_rounds=True, certainty=True, **int4), one('a-chat-auto-b', texts['chat'], 128, time_rounds=True, certainty=True, **int4)]
scenarios += [one('a-%s-auto' % name, texts[name], 256, time_rounds=True, certainty=True, **int4) for name in ('code', 'prose')]
ways = [('on', dict()), ('nojoin', dict(split_join=False)), ('norows', dict(state_by_head=False)), ('neither', dict(split_join=False, state_by_head=False)), ('nohead', dict(draft=False))]


def read_one(name, prompt, extra):
    head = extra.get('draft') is not False
    return one(name, prompt, 64 if head else 8, time_rounds=head, certainty=head, **int4, **extra)


for order, kinds in (('a', ways), ('b', list(reversed(ways)))):
    scenarios += [read_one('r4k-%s-%s' % (label, order), long4, extra) for label, extra in kinds]
scenarios += [read_one('l16k-%s' % label, long16, extra) for label, extra in ways if label in ('on', 'neither', 'nohead')]
assert len(scenarios) <= 40 and len({s['name'] for s in scenarios}) == len(scenarios), len(scenarios)
(base / 'scenarios.json').write_text(json.dumps(scenarios), encoding='utf-8')
print(len(scenarios), [s['name'] for s in scenarios])
