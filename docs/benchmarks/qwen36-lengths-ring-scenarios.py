"""PERF-331: reading and writing on the ring of 16 across prompt and context lengths, at an emulated 1 Gbit/s (4-bit wire), drafts on.
Prompts: real source files of the repository through the model's pinned tokenizer, a segment of its own for every length (500, 2,000, 8,000, 16,000, 32,000 tokens, nothing repeated), plus the 4,000-token file of
the earlier runs. At each length the read "before" (the integer kernel reading the codes, two parts) and "new" (the signed kernel, PERF-328, and the reading lanes, PERF-329; beyond the split's length without
lanes); at 4,000 also the signed kernel alone and four parts without lanes, each way twice with the order mirrored; 32,000 only new. Every new read writes 128 tokens: the writing at that context. Writing at
a short context (chat, code, prose), 4 and 8 users writing together, the sums timed alone (against the exchange thread's time in a read's sums, PERF-330), a 2,000-token text joining two writers in pieces and in
whole passes (PERF-324). Reads scenarios-first.json; writes scenarios.json. Run from the repository root with the Python that has the tokenizers library."""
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
lengths = [500, 2000, 8000, 16000, 32000]
assert len(pool) >= sum(lengths), len(pool)
texts, at = {}, 0
for n in lengths:
    texts[n] = pool[at:at + n]
    at += n

first = {s['name']: s for s in json.loads((base / 'scenarios-first.json').read_text(encoding='utf-8'))}
gigabit = {k: first['gigabit'][k] for k in ('link', 'datagram', 'min_datagrams')}
stop = first['default-long']['stop']
chat, code, prose, long4 = (first[n]['prompt'] for n in ('default-chatcode', 'default-code', 'default-prose', 'default-long'))
texts[4000] = long4
int4 = dict(wire='int4', **gigabit)
before, new = dict(signed=False), dict(read_lanes=True)


def one(name, prompt, tokens, **more):
    return dict(name=name, prompt=prompt, tokens=tokens, **int4, **more)


def read(n, way, extra, writes, run=''):
    # a read that writes: the ring times its rounds under this network, then writes on with drafts
    return one('l%d-%s%s' % (n, way, run), texts[n], writes, stop=[], time_rounds=writes >= 64, **extra)


scenarios = [one('warm-up', chat, 32, stop=stop)]
scenarios += [one('w-chat', chat, 128, stop=stop, time_rounds=True, certainty=True), one('w-code', code, 256, stop=stop, time_rounds=True, certainty=True),
              one('w-prose', prose, 256, stop=stop, time_rounds=True, certainty=True)]
for n in (500, 2000):
    scenarios += [read(n, 'before', before, 8), read(n, 'new', new, 128)]
ways = [('before', before, 8), ('signed', {}, 8), ('new', new, 128), ('parts4', dict(read_parts=4), 8)]
scenarios += [read(4000, w, e, t, '-a') for w, e, t in ways] + [read(4000, w, e, t, '-b') for w, e, t in ways[::-1]]
for n in (8000, 16000):
    scenarios += [read(n, 'new', new, 128), read(n, 'before', before, 8)]
scenarios += [read(32000, 'new', new, 128)]
prompts = [chat, code, prose] + [long4[a:a + 200] for a in range(0, 1000, 200)]
scenarios += [dict(name='u%d-together' % u, prompt=prompts[0], others=prompts[1:u], tokens=96, stop=[], time_rounds=True, **int4) for u in (4, 8)]
scenarios += [one('sums-alone', chat, 4, stop=[], time_sums=True)]
joined = dict(prompt=chat, others=[code[:200]], tokens=700, stop=[], join=long4[:2000], join_after=8, join_tokens=16, **int4)
scenarios += [dict(name='join-pieces', **joined), dict(name='join-whole', read_piece=1 << 20, **joined)]
scenarios += [one('w-chat-again', chat, 128, stop=stop, time_rounds=True, certainty=True)]
assert len(scenarios) <= 40 and len({s['name'] for s in scenarios}) == len(scenarios), len(scenarios)
(base / 'scenarios.json').write_text(json.dumps(scenarios), encoding='utf-8')
print(len(scenarios), [s['name'] for s in scenarios])
print('segments of', lengths, 'tokens from', len(pool), 'tokens of', len(files), 'files')
