"""The scenarios of the ring run that measures a round's rows in one message (PERF-285), on the split node files with the draft head. The most important first.
A: 1 Gbit/s emulated, 4-bit wire, the chat text: without drafts, then every round with 1, 2 and 3 drafts, the rows in one message, in two parts and one row a part (as before).
B: the ring's own choice against no drafts on the four texts.
C: the 4,000-token prompt with 1, 2 and 3 drafts in one message.
D: the fast network.
Reads scenarios-first.json; writes scenarios.json. Run from the repository root."""
import json
from pathlib import Path

base = Path('.local-lab/qwen36')
first = {s['name']: s for s in json.loads((base / 'scenarios-first.json').read_text(encoding='utf-8'))}
gigabit = {k: first['gigabit'][k] for k in ('link', 'datagram', 'min_datagrams')}
stop = first['default-long']['stop']
texts = {'chat': first['default-chatcode']['prompt'], 'code': first['default-code']['prompt'], 'prose': first['default-prose']['prompt'], 'long': first['default-long']['prompt']}


def one(name, prompt, tokens=128, **more):
    return dict(name=name, prompt=prompt, tokens=tokens, stop=stop, **more)


int4 = dict(wire='int4', **gigabit)
scenarios = [one('warm-up', texts['chat'], 32), one('g-chat-none-0', texts['chat'], draft=False, **int4)]
for k in (1, 2, 3):
    scenarios.append(one('g-chat-set%d-one' % k, texts['chat'], drafts=k, **int4))
    scenarios.append(one('g-chat-set%d-rows' % k, texts['chat'], drafts=k, round_parts=8, **int4))
    if k > 1:
        scenarios.append(one('g-chat-set%d-two' % k, texts['chat'], drafts=k, round_parts=2, **int4))
scenarios.append(one('g-chat-none-1', texts['chat'], draft=False, **int4))
for name in ('chat', 'code', 'prose', 'long'):
    if name != 'chat':
        scenarios.append(one('g-%s-none' % name, texts[name], draft=False, **int4))
    scenarios.append(one('g-%s-head' % name, texts[name], draft=True, **int4))
for k in (1, 2, 3):
    scenarios.append(one('g-long-set%d-one' % k, texts['long'], drafts=k, **int4))
scenarios.append(one('fast-chat-none', texts['chat'], draft=False, wire='q8'))
scenarios.append(one('fast-chat-set1-one', texts['chat'], drafts=1, wire='q8'))
scenarios.append(one('fast-chat-set1-rows', texts['chat'], drafts=1, round_parts=8, wire='q8'))
scenarios.append(one('fast-chat-head', texts['chat'], draft=True, wire='q8'))
assert len(scenarios) <= 40 and len({s['name'] for s in scenarios}) == len(scenarios)
(base / 'scenarios.json').write_text(json.dumps(scenarios), encoding='utf-8')
print(len(scenarios), [s['name'] for s in scenarios])
