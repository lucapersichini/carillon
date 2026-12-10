"""The scenarios of the ring run that asks whether PERF-304 (the 4-bit wire's rounding in one loop) is what made the writing with drafts faster in PERF-305: the same program, the same machines, the one loop on ("new") and off
("old": a block at a time, as before PERF-304; the same bits), in turn (new, old, old, new, or the mirror of it) so that a drift of the machines or of the cloud's network does not pass for a difference.
S: the sums alone (`time_sums`) under the emulated 1 Gbit/s, new and old.
A: writing as the application chooses, drafts on: chat and code four times each, prose twice.
O: chat with the sums of a round's rows always in flight (`overlap`), four times: the same layout in both ways, so a difference is not the ring's choice at start.
R: the 4,000-token source file read with no draft head, 2 parts a pass, four times.
Reads scenarios-first.json; writes scenarios.json. Run from the repository root."""
import json
from pathlib import Path

base = Path('.local-lab/qwen36')
first = {s['name']: s for s in json.loads((base / 'scenarios-first.json').read_text(encoding='utf-8'))}
gigabit = {k: first['gigabit'][k] for k in ('link', 'datagram', 'min_datagrams')}
stop = first['default-long']['stop']
texts = {'chat': first['default-chatcode']['prompt'], 'code': first['default-code']['prompt'], 'prose': first['default-prose']['prompt']}
long4 = first['default-long']['prompt']
int4 = dict(wire='int4', **gigabit)


def one(name, prompt, tokens, way, **more):
    return dict(name='%s-%s' % (name, way), prompt=prompt, tokens=tokens, stop=stop, one_pass_rounding=way.startswith('new'), **int4, **more)


def turns(name, prompt, tokens, ways, **more):
    return [one(name, prompt, tokens, way, **more) for way in ways]


scenarios = [one('warm-up', texts['chat'], 32, 'new', draft=False)]
scenarios += turns('s-sums', texts['chat'], 2, ['new', 'old'], draft=False, time_sums=True)
scenarios += turns('a-chat', texts['chat'], 128, ['new-1', 'old-1', 'old-2', 'new-2'], time_rounds=True, certainty=True)
scenarios += turns('a-code', texts['code'], 256, ['old-1', 'new-1', 'new-2', 'old-2'], time_rounds=True, certainty=True)
scenarios += turns('a-prose', texts['prose'], 256, ['new-1', 'old-1'], time_rounds=True, certainty=True)
scenarios += turns('o-chat', texts['chat'], 128, ['old-1', 'new-1', 'new-2', 'old-2'], time_rounds=True, certainty=True, overlap=True)
scenarios += turns('r-parts2', long4, 8, ['new-1', 'old-1', 'old-2', 'new-2'], draft=False, read_parts=2)
assert len(scenarios) <= 40 and len({s['name'] for s in scenarios}) == len(scenarios), len(scenarios)
(base / 'scenarios.json').write_text(json.dumps(scenarios), encoding='utf-8')
print(len(scenarios), [s['name'] for s in scenarios])
