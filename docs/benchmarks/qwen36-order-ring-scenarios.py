"""PERF-307: why do the drafted scenarios of two launches run 15 percent slower than those of two others? In the slow ones they came right after the start; in a slow launch's own later scenarios the draft head was
fast again; the same programs, alone on a laptop, do not differ and a long read before changes nothing there. So the same drafted chat on the ring of 16, with the same program, at different moments:
early: right after a drafted warm-up on the run's own wire (as the slow launches began);
idle: after every node waited 90 seconds doing nothing;
read: after the 4,000-token source file read with no draft head;
sums: after the sums timed alone (what the fast launches ran before their drafted writing).
Every result holds what the machine did while it wrote (`machine`). Reads scenarios-first.json; writes scenarios.json. Run from the repository root."""
import json
from pathlib import Path

base = Path('.local-lab/qwen36')
first = {s['name']: s for s in json.loads((base / 'scenarios-first.json').read_text(encoding='utf-8'))}
gigabit = {k: first['gigabit'][k] for k in ('link', 'datagram', 'min_datagrams')}
stop = first['default-long']['stop']
chat, long4 = first['default-chatcode']['prompt'], first['default-long']['prompt']
int4 = dict(wire='int4', **gigabit)


def one(name, prompt, tokens, **more):
    return dict(name=name, prompt=prompt, tokens=tokens, stop=stop, **more)


def chats(moment, **before):
    return [one('a-chat-%s-%d' % (moment, i), chat, 128, time_rounds=True, certainty=True, **int4, **(before if i == 1 else {})) for i in (1, 2)]


scenarios = [one('warm-up', chat, 32)]
scenarios += chats('early')
scenarios += chats('idle', idle_s=90)
scenarios += [one('r-long', long4, 8, draft=False, read_parts=2, **int4)] + chats('read')
scenarios += [one('s-sums', chat, 2, draft=False, time_sums=True, **int4)] + chats('sums')
assert len(scenarios) <= 40 and len({s['name'] for s in scenarios}) == len(scenarios), len(scenarios)
(base / 'scenarios.json').write_text(json.dumps(scenarios), encoding='utf-8')
print(len(scenarios), [s['name'] for s in scenarios])
