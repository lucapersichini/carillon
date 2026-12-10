"""The scenarios of the ring run that measures the full attention over a long context (the BF16 cache and its thread count), everything in groups of four, and looks again at the stall of the first scenario with groups
(PERF-259). Reads the prompts from the first run's scenarios (kept as scenarios-first.json) and writes scenarios.json. Run from the repository root."""
import json
from pathlib import Path

base = Path('.local-lab/qwen36')
first = base / 'scenarios-first.json'
if not first.exists():
    first.write_bytes((base / 'scenarios.json').read_bytes())
by_name = {s['name']: s for s in json.loads(first.read_text(encoding='utf-8'))}


def one(name, prompt_of, radix=4, prompt=None, tokens=None, **more):
    source = by_name[prompt_of]
    return dict(name=name, prompt=prompt or source['prompt'], tokens=tokens or source['tokens'], stop=source['stop'], radix=radix, **more)


# a warm-up by the butterfly, then the first scenario with groups of four of the launch (where the stall was) and its repetition
scenarios = [one('warm-up', 'default-chatcode', 2), one('first-r4', 'default-chatcode'), one('second-r4', 'default-chatcode')]
# after 4,000 tokens: the attention's threads (1: as before; 2: the node's; 4) and the cache (f32, bf16), all six and then back
ways = [('f32-t1', dict(attention_threads=1)), ('f32-t2', dict(attention_threads=2)), ('f32-t4', dict(attention_threads=4)),
        ('bf16-t1', dict(attention_threads=1, cache='bf16')), ('bf16-t2', dict(attention_threads=2, cache='bf16')), ('bf16-t4', dict(attention_threads=4, cache='bf16'))]
scenarios += [one('long-%s-a' % name, 'default-long', **extra) for name, extra in ways]
scenarios += [one('long-%s-b' % name, 'default-long', **extra) for name, extra in reversed(ways)]
# a short prompt: the cache must not cost there
scenarios += [one('chatcode-%s-%d' % (cache, i), 'default-chatcode', cache=cache) for i, cache in enumerate(('f32', 'bf16', 'bf16', 'f32'))]
# twice as long a context (the long prompt twice over: only its length matters here)
twice = by_name['default-long']['prompt'] * 2
scenarios += [one('twice-f32', 'default-long', prompt=twice, attention_threads=1), one('twice-bf16', 'default-long', prompt=twice, attention_threads=4, cache='bf16')]
(base / 'scenarios.json').write_text(json.dumps(scenarios), encoding='utf-8')
print(len(scenarios), [s['name'] for s in scenarios], len(twice))
