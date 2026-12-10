"""The scenarios of the ring run that measures writing with the draft head (PERF-284), on split node files that hold the head. The most important first: a run cut short loses the last ones.
A: writing 128 tokens at an emulated 1 Gbit/s with a switch (the 4-bit wire the ring takes there), without the head and with it (the ring's own choice), four texts of 33 to 4,000 tokens, two of them twice in mirrored order.
B: the same card, every round with 1, 2 and 3 drafts: what a round costs by its drafts, to check the ring's choice.
C: a 16,000-token prompt read with and without the head: what the head costs on reading.
D: the fast network (8-bit wire): the ring's choice must not make writing slower there.
E: the 8-bit wire at 1 Gbit/s, to compare with the earlier runs.
Reads scenarios-first.json and the 16,000-token prompt of the split run; writes scenarios.json. Run from the repository root."""
import json
from pathlib import Path

base = Path('.local-lab/qwen36')
first = {s['name']: s for s in json.loads((base / 'scenarios-first.json').read_text(encoding='utf-8'))}
gigabit = {k: first['gigabit'][k] for k in ('link', 'datagram', 'min_datagrams')}
stop = first['default-long']['stop']
texts = {'chat': first['default-chatcode']['prompt'], 'code': first['default-code']['prompt'], 'prose': first['default-prose']['prompt'], 'long': first['default-long']['prompt']}
split_run = {s['name']: s for s in json.loads((base / 'scenarios.json.before-draft-run').read_text(encoding='utf-8'))}
sixteen = split_run['gig-16k-whole-0']['prompt']
assert len(sixteen) == 16000


def one(name, prompt, tokens=128, **more):
    return dict(name=name, prompt=prompt, tokens=tokens, stop=stop, **more)


int4 = dict(wire='int4', **gigabit)
none, head = dict(draft=False), dict(draft=True)
scenarios = [one('warm-up', texts['chat'], 32)]
for name, order in (('chat', (none, head, head, none)), ('code', (none, head)), ('prose', (head, none)), ('long', (none, head, head, none))):
    for i, way in enumerate(order):
        scenarios.append(one('g-%s-%s-%d' % (name, 'head' if way['draft'] else 'none', i), texts[name], **way, **int4))
for name in ('chat', 'long'):
    for k in (1, 2, 3):
        scenarios.append(one('g-%s-set%d' % (name, k), texts[name], drafts=k, **int4))
scenarios.append(one('g-16k-head', sixteen, 32, **head, **int4))
scenarios.append(one('g-16k-none', sixteen, 32, **none, **int4))
for name in ('chat', 'long'):
    scenarios.append(one('fast-%s-none' % name, texts[name], **none, wire='q8'))
    scenarios.append(one('fast-%s-head' % name, texts[name], **head, wire='q8'))
    scenarios.append(one('fast-%s-set1' % name, texts[name], drafts=1, wire='q8'))
scenarios.append(one('g-chat-q8-none', texts['chat'], **none, wire='q8', **gigabit))
scenarios.append(one('g-chat-q8-head', texts['chat'], **head, wire='q8', **gigabit))
assert len(scenarios) <= 40 and len({s['name'] for s in scenarios}) == len(scenarios)
(base / 'scenarios.json').write_text(json.dumps(scenarios), encoding='utf-8')
print(len(scenarios), [s['name'] for s in scenarios])
