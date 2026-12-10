"""The scenarios of the ring run that confirms PERF-294 (the gate's cost from the rounds, a pool of buffers), PERF-296 (states shared, not copied) and PERF-297 (the draft head reads a window of a long prompt), on the split node
files with the draft head. Drafts are always on (the owner: only drafts-on speeds).
A: at an emulated 1 Gbit/s, 4-bit wire, chat, code and prose as the application chooses by itself (the ring times its rounds, the head's certainty decides the drafts): the writing speed against PERF-293's 54 tokens a second.
B: the fast network (8-bit wire), chat, as the application chooses: drafting must no longer lose there (PERF-293: 49.9 against 53.8 without).
W: the long prompts (4,000 and 16,000 tokens, from the first run's text, repeated): the head reading all of it (`draft_window` 0), the default window (2,048), a window of 512; and the reading with no head, ONLY as the reference of what the
   head costs the reading. After the prompt 128 tokens are written as the application chooses, with the head's certainty kept: the window's effect on how often drafts are right.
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
# the chat twice (the same scenario as PERF-293's a-chat-auto: the comparison with it, and the first measurement on the cheaper nodes), the code and the prose once
scenarios += [one('a-chat-auto', texts['chat'], 128, time_rounds=True, certainty=True, **int4), one('a-chat-auto-b', texts['chat'], 128, time_rounds=True, certainty=True, **int4)]
scenarios += [one('a-%s-auto' % name, texts[name], 256, time_rounds=True, certainty=True, **int4) for name in ('code', 'prose')]
scenarios += [one('b-chat-auto', texts['chat'], time_rounds=True, wire='q8')]
ways = [('whole', dict(draft_window=0)), ('win2048', dict(draft_window=2048)), ('win512', dict(draft_window=512)), ('nohead', dict(draft=False))]


def long_one(name, prompt, label, extra):
    head = extra.get('draft') is not False
    return one(name, prompt, 128 if head else 8, time_rounds=head, certainty=head, **int4, **extra)


# 4,000 tokens: the four ways and back
for order, kinds in (('a', ways), ('b', list(reversed(ways)))):
    scenarios += [long_one('w4k-%s-%s' % (label, order), long4, label, extra) for label, extra in kinds]
# 16,000 tokens: about two and a half minutes a reading, so the head reading all of it, the window and the reference only
scenarios += [long_one('w16k-%s' % label, long16, label, extra) for label, extra in ways if label != 'win512']
assert len(scenarios) <= 40 and len({s['name'] for s in scenarios}) == len(scenarios), len(scenarios)
(base / 'scenarios.json').write_text(json.dumps(scenarios), encoding='utf-8')
print(len(scenarios), [s['name'] for s in scenarios])
