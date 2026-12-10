"""The scenarios of the next ring run: (1) how long a 4,000-token prompt takes to read at an emulated 1 Gbit/s with a switch, the reference of the owner's choice, as before this change (whole passes, butterfly), halved,
in parts, both, and both with 3 compute threads, each twice and in mirrored order (PERF-262); (2) the same on the fast network, before and after; (3) writing at the emulated 1 Gbit/s one token at a time, with the
guesses taken from the continuation the ring wrote before (all right, then all wrong), with the real lookup (PERF-263), and right and wrong with the two positions' sums one after the other instead of in flight together
(PERF-266), each twice and in mirrored order; (4) the hunt of the stall of PERF-259 with the loss
counters, as much as fits. Reads the prompts from the first run's scenarios (kept as scenarios-first.json) and writes scenarios.json. Run from the repository root."""
import json
from pathlib import Path

base = Path('.local-lab/qwen36')
first = base / 'scenarios-first.json'
if not first.exists():
    first.write_bytes((base / 'scenarios.json').read_bytes())
by_name = {s['name']: s for s in json.loads(first.read_text(encoding='utf-8'))}
gigabit = {k: by_name['gigabit'][k] for k in ('link', 'datagram', 'min_datagrams')}
before = dict(read_parts=1, halving=False)


def one(name, prompt_of, tokens, **more):
    source = by_name[prompt_of]
    return dict(name=name, prompt=source['prompt'], tokens=tokens, stop=source['stop'], **more)


ways = [('before', before), ('halved', dict(read_parts=1)), ('parts', dict(halving=False)), ('both', {}), ('both-t3', dict(threads=3))]
scenarios = [one('warm-up', 'default-chatcode', 64)]
for turn, order in enumerate((ways, list(reversed(ways)))):
    scenarios += [one('gig-%s-%d' % (name, turn), 'default-long', 64, **gigabit, **extra) for name, extra in order]
scenarios += [one('fast-%s-%d' % (name, i), 'default-long', 64, **extra) for i, (name, extra) in enumerate((('before', before), ('both', {}), ('both', {}), ('before', before)))]
# the continuation the ring wrote for this prompt with the same bits (groups of four, the integer kernel, the 8-bit wire): the guesses taken from it are right
known = {s['name']: s['tokens'] for s in json.loads(Path('docs/benchmarks/qwen36-ring-context-node0.json').read_text(encoding='utf-8'))['scenarios']}['chatcode-f32-0'][:64]
assert by_name['default-chatcode']['prompt'] and len(known) == 64
wrong = [(t + 1) % 200000 for t in known]
writing = [('plain', {}), ('right', dict(guess=True, guess_from=known)), ('wrong', dict(guess=True, guess_from=wrong)), ('lookup', dict(guess=True)),
           ('right-turn', dict(guess=True, guess_from=known, overlap=False)), ('wrong-turn', dict(guess=True, guess_from=wrong, overlap=False))]
for turn, order in enumerate((writing, list(reversed(writing)))):
    scenarios += [one('write-%s-%d' % (name, turn), 'default-chatcode', 64, **gigabit, **extra) for name, extra in order]
for block in range(2):
    scenarios.append(one('stall-long-%d' % block, 'default-long', 32))
    scenarios += [one('stall-short-%d-%d' % (block, i), 'default-chatcode', 64) for i in range(5)]
assert len(scenarios) <= 40
(base / 'scenarios.json').write_text(json.dumps(scenarios), encoding='utf-8')
print(len(scenarios), [s['name'] for s in scenarios][:12], '...')
