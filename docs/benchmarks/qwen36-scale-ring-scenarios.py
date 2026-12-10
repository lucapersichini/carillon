"""The scenarios of the scale runs (2026-12-10): the real model on rings of 2, 4 and 8 machines (every share made from the 16 node files, PERF-349), 1 Gbit/s emulated, 4-bit wire, everything the program does
by default (drafts, reading lanes, copies with the brake). Nothing is switched except the node's threads, which is the one thing a ring of fewer, bigger shares can use more of: every kind runs at 2 threads (the
setting of the ring of 16, PERF-257) and at 4 (and, on the 8-core machines of the ring of 2, at 8). The same texts, in the same order, as make_current_scenarios.py (PERF-359): a chat written alone (128 tokens),
4 writers together (160 tokens each), a 4,000-token read with 24 tokens written, one 16,000-token read with 128 written at the most threads; the writing again at the end (mirrored order), to see a drift.
Reads scenarios-first.json and the repository's source files; writes .local-lab/scale-N/scenarios.json, N from MESH_RING_NODES. Run from the repository root with the Python that has tokenizers."""
import hashlib
import json
import os
from pathlib import Path

from tokenizers import Tokenizer

n = int(os.environ['MESH_RING_NODES']); assert n in (2, 4, 8)
base = Path('.local-lab/qwen36'); work = Path('.local-lab/scale-%d' % n); work.mkdir(exist_ok=True)
pinned = (base / 'make_inputs.py').read_text(encoding='utf-8').split("TOKENIZER_SHA256 = '")[1].split("'")[0]
assert hashlib.sha256((base / 'download' / 'tokenizer.json').read_bytes()).hexdigest() == pinned, 'download/tokenizer.json is not the pinned one'
tokenizer = Tokenizer.from_file(str(base / 'download' / 'tokenizer.json'))
files = ['crates/mesh-engine/src/qwen36.rs', 'crates/mesh-engine/src/qwen36/ring.rs', 'apps/mesh-peer/src/udp_link.rs', 'crates/mesh-engine/src/intmat.rs', 'crates/mesh-engine/src/overlapped.rs',
         'apps/mesh-peer/src/udp_exchange.rs', 'crates/mesh-engine/src/nemotron_ring.rs']
pool = []
for name in files:
    pool += tokenizer.encode(Path(name).read_text(encoding='utf-8'), add_special_tokens=False).ids
assert len(pool) >= 16000, len(pool)
long16 = pool[:16000]
first = {s['name']: s for s in json.loads((base / 'scenarios-first.json').read_text(encoding='utf-8'))}
gigabit = {k: first['gigabit'][k] for k in ('link', 'datagram', 'min_datagrams')}
stop = first['default-long']['stop']
chat, code, prose, long4 = (first[x]['prompt'] for x in ('default-chatcode', 'default-code', 'default-prose', 'default-long'))
prompts = [chat, code, prose] + [long4[at:at + 200] for at in (0, 700, 1400, 2100, 2800)]
int4 = dict(wire='int4', **gigabit)
threads = {8: (2, 4), 4: (2, 4, 8), 2: (2, 4, 8)}[n]


def alone(t, run):
    return dict(name='w-t%d-%s' % (t, run), prompt=chat, tokens=128, stop=stop, time_rounds=True, certainty=True, threads=t, **int4)


def together(t, run):
    return dict(name='u4-t%d-%s' % (t, run), prompt=prompts[0], others=prompts[1:4], tokens=160, stop=[], time_rounds=True, threads=t, **int4)


def reading(t, count, prompt, writes, run):
    return dict(name='r%d-t%d-%s' % (count, t, run), prompt=prompt, tokens=writes, stop=[], time_rounds=writes >= 64, threads=t, **int4)


def block(run):
    out = []
    for t in threads:
        out += [alone(t, run), together(t, run), reading(t, 4000, long4, 24, run)]
    return out


scenarios = [dict(name='warm-up', prompt=chat, tokens=32, threads=threads[0], **int4)]
scenarios += block('a')
scenarios += [reading(threads[-1], 16000, long16, 128, 'a')]
scenarios += list(reversed(block('b')))
assert len(scenarios) <= 40 and len({s['name'] for s in scenarios}) == len(scenarios), len(scenarios)
(work / 'scenarios.json').write_text(json.dumps(scenarios), encoding='utf-8')
print(n, len(scenarios), [s['name'] for s in scenarios])
