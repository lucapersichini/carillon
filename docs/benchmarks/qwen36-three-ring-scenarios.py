"""PERF-335: the three changes of 2026-12-03 evening on the ring of 16, before and after in one launch, at an emulated 1 Gbit/s (4-bit wire), drafts on.
- PERF-332 (writing past the split: sums of a round's rows in flight): "overlap": false is as before past the split.
- PERF-333 (the draft head's catch-up read by the rows' owners): "head_by_owners": false is as before.
- PERF-334 (the long sums' 4-bit rounding by vector): "vector_rounding": false is as before.
A read followed by writing shows all three in its own phases: the read (334; the head's sums at the first draft are another wire), the first drafted round (333), the later rounds past the split (332). At 4,000 tokens
(a file of the earlier runs) before, after and after with the reading lanes (PERF-329, off by default), each twice with the order mirrored; at 16,000 (a segment of the repository's source, the split at 8,192)
before and after twice, mirrored, writing 128 tokens each; at 8,000 with the split from 4,096 (rows of the head's catch-up past the split) the catch-up as before and by owners; the sums alone with the rounding
by value and by vector. Writing at a short context once first and last. Reads scenarios-first.json; writes scenarios.json. Run from the repository root with the Python that has the tokenizers library."""
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

base = Path('.local-lab/qwen36')
pinned = (base / 'make_inputs.py').read_text(encoding='utf-8').split("TOKENIZER_SHA256 = '")[1].split("'")[0]
assert hashlib.sha256((base / 'download' / 'tokenizer.json').read_bytes()).hexdigest() == pinned, 'download/tokenizer.json is not the pinned one'
tokenizer = Tokenizer.from_file(str(base / 'download' / 'tokenizer.json'))
files = ['crates/mesh-engine/src/qwen36.rs', 'crates/mesh-engine/src/qwen36/ring.rs', 'apps/mesh-peer/src/udp_link.rs', 'crates/mesh-engine/src/intmat.rs', 'crates/mesh-engine/src/overlapped.rs',
         'apps/mesh-peer/src/udp_exchange.rs', 'crates/mesh-engine/src/nemotron_ring.rs']
pool = []
for name in files:
    pool += tokenizer.encode(Path(name).read_text(encoding='utf-8'), add_special_tokens=False).ids
assert len(pool) >= 24000, len(pool)
long16, long8 = pool[:16000], pool[16000:24000]

first = {s['name']: s for s in json.loads((base / 'scenarios-first.json').read_text(encoding='utf-8'))}
gigabit = {k: first['gigabit'][k] for k in ('link', 'datagram', 'min_datagrams')}
stop = first['default-long']['stop']
chat, long4 = first['default-chatcode']['prompt'], first['default-long']['prompt']
int4 = dict(wire='int4', **gigabit)
before = dict(vector_rounding=False, head_by_owners=False)
after = {}
lanes = dict(read_lanes=True)


def one(name, prompt, tokens, **more):
    return dict(name=name, prompt=prompt, tokens=tokens, **int4, **more)


def read(n, prompt, way, extra, writes, run):
    return one('l%d-%s-%s' % (n, way, run), prompt, writes, stop=[], time_rounds=writes >= 64, **extra)


scenarios = [one('warm-up', chat, 32, stop=stop)]
scenarios += [one('w-chat', chat, 128, stop=stop, time_rounds=True, certainty=True)]
ways = [('before', before, 24), ('after', after, 24), ('lanes', lanes, 24)]
scenarios += [read(4000, long4, w, e, t, 'a') for w, e, t in ways] + [read(4000, long4, w, e, t, 'b') for w, e, t in ways[::-1]]
# past the split a round's sums never flew before PERF-332
pair = [('before', dict(before, overlap=False), 128), ('after', after, 128)]
scenarios += [read(16000, long16, w, e, t, 'a') for w, e, t in pair] + [read(16000, long16, w, e, t, 'b') for w, e, t in pair[::-1]]
scenarios += [read(8000, long8, 's4k' + w, dict(split_from=4096, **e), 24, 'a') for w, e in (('before', dict(head_by_owners=False)), ('after', {}))]
scenarios += [one('sums-%s' % w, chat, 4, stop=[], time_sums=True, **e) for w, e in (('before', dict(vector_rounding=False)), ('after', {}))]
scenarios += [one('w-chat-again', chat, 128, stop=stop, time_rounds=True, certainty=True)]
assert len(scenarios) <= 40 and len({s['name'] for s in scenarios}) == len(scenarios), len(scenarios)
(base / 'scenarios.json').write_text(json.dumps(scenarios), encoding='utf-8')
print(len(scenarios), [s['name'] for s in scenarios])
