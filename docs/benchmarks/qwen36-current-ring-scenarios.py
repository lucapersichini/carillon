"""The ring of 16 with the program as it is after the roadmap's R1 to R5 work (every link with keys of its own, the log written by a thread of its own, the node's share made from the files of 16), at an emulated
1 Gbit/s (4-bit wire), everything the program does by default (drafts, reading lanes, drafts for several writers, copies with the brake). Nothing is switched: the question is whether the ring starts, writes the
tokens it wrote before and runs about as fast as in the launches of 2026-12-03 to 2026-12-05 (PERF-335, PERF-342, PERF-346), and how it does with four writers (the interface's default number of conversations).
Each kind twice, the order mirrored: a chat written alone (128 tokens), 2, 3 and 4 writers together (160 tokens each), a 4,000-token read with 24 tokens written, a 16,000-token read with 128 written, one read
of 31,944 tokens with 128 written. Reads scenarios-first.json and the repository's source files (the same ones as PERF-335's reads); writes scenarios.json. Run from the repository root with the Python that has the
tokenizers library: .local-lab/qwen36/make_current_scenarios.py is the local copy."""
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
# the 31,944-token read: more of the repository's own source, after the first 24,000
for name in ['crates/mesh-engine/src/prefill.rs', 'crates/mesh-engine/src/fine.rs', 'crates/mesh-engine/src/lowrank.rs', 'crates/mesh-engine/src/linear.rs', 'crates/mesh-engine/src/rowkernels.rs',
             'crates/mesh-engine/src/relu2.rs', 'crates/mesh-engine/src/hybrid_emulator.rs', 'apps/mesh-peer/examples/qwen-ring-node.rs']:
    pool += tokenizer.encode(Path(name).read_text(encoding='utf-8'), add_special_tokens=False).ids
assert len(pool) >= 32000, len(pool)
long16, long32 = pool[:16000], pool[:31944]

first = {s['name']: s for s in json.loads((base / 'scenarios-first.json').read_text(encoding='utf-8'))}
gigabit = {k: first['gigabit'][k] for k in ('link', 'datagram', 'min_datagrams')}
stop = first['default-long']['stop']
chat, code, prose, long4 = (first[n]['prompt'] for n in ('default-chatcode', 'default-code', 'default-prose', 'default-long'))
prompts = [chat, code, prose] + [long4[at:at + 200] for at in (0, 700, 1400, 2100, 2800)]
int4 = dict(wire='int4', **gigabit)


def alone(run):
    return dict(name='w-chat-%s' % run, prompt=chat, tokens=128, stop=stop, time_rounds=True, certainty=True, **int4)


def together(users, run):
    return dict(name='u%d-%s' % (users, run), prompt=prompts[0], others=prompts[1:users], tokens=160, stop=[], time_rounds=True, **int4)


def reading(n, prompt, writes, run):
    return dict(name='r%d-%s' % (n, run), prompt=prompt, tokens=writes, stop=[], time_rounds=writes >= 64, **int4)


def block(run):
    return [alone(run)] + [together(u, run) for u in (2, 3, 4)] + [reading(4000, long4, 24, run), reading(16000, long16, 128, run)]


scenarios = [dict(name='warm-up', prompt=chat, tokens=32, **int4)]
scenarios += block('a')
scenarios += [reading(31944, long32, 128, 'a')]
scenarios += list(reversed(block('b')))
scenarios += [alone('c')]
assert len(scenarios) <= 40 and len({s['name'] for s in scenarios}) == len(scenarios), len(scenarios)
(base / 'scenarios.json').write_text(json.dumps(scenarios), encoding='utf-8')
print(len(scenarios), [s['name'] for s in scenarios])
