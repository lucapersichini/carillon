"""The scenarios of the diagnostic ring run (PERF-291, PERF-292), on the split node files with the draft head. The most important first.
S: the sums alone under 1 Gbit/s emulated and under the fast network: by rows, where a sum's time goes (one row and four), one and two rows of 80 sums in turn against in flight in each way of waiting (no computing, and
   80 us of computing between).
P: where the computing of a row goes (PERF-292): a lone token with and without reading the next weights ahead, a round with 1 draft a row a part and in one message, each with the time of every call by part and
   with and without the reading ahead.
C: the head's certainty about each draft against whether the model took it: 3 drafts a round on the chat, the code and the prose.
A: 1 Gbit/s emulated, 4-bit wire, the chat text: without drafts, then every round with 1, 2 and 3 drafts, one row a part, the sums in turn against in flight, twice each in alternation.
B: the ring's own choice timed under the same network, against the above.
D: the fast network (8-bit wire): without drafts, 1 draft in turn and in flight.
Reads scenarios-first.json; writes scenarios.json. Run from the repository root."""
import json
from pathlib import Path

base = Path('.local-lab/qwen36')
first = {s['name']: s for s in json.loads((base / 'scenarios-first.json').read_text(encoding='utf-8'))}
gigabit = {k: first['gigabit'][k] for k in ('link', 'datagram', 'min_datagrams')}
stop = first['default-long']['stop']
texts = {'chat': first['default-chatcode']['prompt'], 'code': first['default-code']['prompt'], 'prose': first['default-prose']['prompt']}
chat = texts['chat']


def one(name, prompt, tokens=128, **more):
    return dict(name=name, prompt=prompt, tokens=tokens, stop=stop, **more)


int4 = dict(wire='int4', **gigabit)
scenarios = [one('warm-up', chat, 32), one('s-gigabit', chat, 4, draft=False, time_sums=True, **int4), one('s-fast', chat, 4, draft=False, time_sums=True, wire='q8'),
             # P: the computing of a row
             one('p-plain-ahead', chat, draft=False, time_parts=True, read_ahead=True, **int4), one('p-plain-no-ahead', chat, draft=False, time_parts=True, read_ahead=False, **int4),
             one('p-set1-rows', chat, drafts=1, round_parts=8, time_parts=True, read_ahead=True, **int4), one('p-set1-one-ahead', chat, drafts=1, round_parts=1, time_parts=True, read_ahead=True, **int4),
             one('p-set1-one-no-ahead', chat, drafts=1, round_parts=1, time_parts=True, read_ahead=False, **int4), one('p-set1-rows-no-ahead', chat, drafts=1, round_parts=8, time_parts=True, read_ahead=False, **int4)]
# C: the head's certainty
for name in ('chat', 'code', 'prose'):
    scenarios.append(one('c-%s' % name, texts[name], 256, drafts=3, round_parts=8, certainty=True, **int4))
scenarios.append(one('g-chat-none-0', chat, draft=False, **int4))
for repeat in (0, 1):
    for k in (1, 2, 3):
        order = (False, True) if (k + repeat) % 2 == 0 else (True, False)
        for flight in order:
            scenarios.append(one('g-chat-set%d-%s-%d' % (k, 'flight' if flight else 'turn', repeat), chat, drafts=k, round_parts=8, overlap=flight, **int4))
scenarios.append(one('g-chat-timed', chat, draft=True, time_rounds=True, **int4))
scenarios.append(one('g-chat-none-1', chat, draft=False, **int4))
scenarios += [one('fast-chat-none', chat, draft=False, wire='q8'), one('fast-chat-set1-turn', chat, drafts=1, round_parts=8, overlap=False, wire='q8'),
              one('fast-chat-set1-flight', chat, drafts=1, round_parts=8, overlap=True, wire='q8')]
assert len(scenarios) <= 40 and len({s['name'] for s in scenarios}) == len(scenarios), len(scenarios)
(base / 'scenarios.json').write_text(json.dumps(scenarios), encoding='utf-8')
print(len(scenarios), [s['name'] for s in scenarios])
