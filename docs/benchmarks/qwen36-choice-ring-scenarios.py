"""The scenarios of the ring run that confirms the choices built on PERF-291 and PERF-292 (PERF-293), on the split node files with the draft head.
A: at an emulated 1 Gbit/s, 4-bit wire, on the chat, the code and the prose texts: without drafts; as the application chooses by itself (the ring times its rounds under the scenario's network, the head's certainty decides
   the drafts); the same with the old rule for the number of drafts (`gate` off); the sums of the rows always in flight with the certainty; never in flight with the certainty.
B: the fast network (8-bit wire): without drafts and as the application chooses by itself (it should not put the sums in flight there).
P: the first row of a round (PERF-292) with 1 thread against 2, and with the sums in flight.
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
scenarios = [one('warm-up', chat, 32)]
for name, text in texts.items():
    tokens = 128 if name == 'chat' else 256
    scenarios += [one('a-%s-none' % name, text, tokens, draft=False, **int4),
                  one('a-%s-auto' % name, text, tokens, time_rounds=True, certainty=True, **int4),
                  one('a-%s-auto-nogate' % name, text, tokens, time_rounds=True, gate=False, **int4),
                  one('a-%s-flight-gated' % name, text, tokens, overlap=True, certainty=True, **int4),
                  one('a-%s-turn-gated' % name, text, tokens, overlap=False, certainty=True, **int4),
                  one('a-%s-none-b' % name, text, tokens, draft=False, **int4)]
scenarios += [one('b-chat-none', chat, draft=False, wire='q8'), one('b-chat-auto', chat, time_rounds=True, wire='q8'), one('b-chat-none-b', chat, draft=False, wire='q8')]
scenarios += [one('p-plain-t2', chat, draft=False, time_parts=True, threads=2, **int4), one('p-plain-t1', chat, draft=False, time_parts=True, threads=1, **int4),
              one('p-set1-rows-t2', chat, drafts=1, round_parts=8, overlap=False, time_parts=True, threads=2, **int4), one('p-set1-rows-t1', chat, drafts=1, round_parts=8, overlap=False, time_parts=True, threads=1, **int4),
              one('p-set1-flight-t2', chat, drafts=1, round_parts=8, overlap=True, time_parts=True, threads=2, **int4)]
assert len(scenarios) <= 40 and len({s['name'] for s in scenarios}) == len(scenarios), len(scenarios)
(base / 'scenarios.json').write_text(json.dumps(scenarios), encoding='utf-8')
print(len(scenarios), [s['name'] for s in scenarios])
