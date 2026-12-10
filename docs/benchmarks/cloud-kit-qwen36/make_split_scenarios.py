"""The scenarios of the run that measures the 4-bit wire and the split attention (PERF-264, PERF-268), on node files that split the attention (they give the whole attention's bits below the split's length).
A: writing at an emulated 1 Gbit/s with a switch, short and after 4,000 tokens, 8-bit and 4-bit wire in mirrored order, and the split from the start after 4,000 (the cost of its exchange).
B: a 16,000-token prompt at the same card, whole (split_from beyond the sequence) and split from 8,192, in mirrored order, and split with the 4-bit wire.
C: a 32,000-token prompt on the fast network, whole and split.
Reads the first run's scenarios (scenarios-first.json) and writes scenarios.json. The long prompts are the repository's own text through the model's tokenizer.
Run from the repository root with the reference venv: D:/mesh-moe-scratch/qwen-ref-venv/Scripts/python.exe -I .local-lab/qwen36/make_split_scenarios.py"""
import hashlib
import json
from pathlib import Path

base = Path('.local-lab/qwen36')
by_name = {s['name']: s for s in json.loads((base / 'scenarios-first.json').read_text(encoding='utf-8'))}
gigabit = {k: by_name['gigabit'][k] for k in ('link', 'datagram', 'min_datagrams')}
TOKENIZER_SHA256 = '5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42'

from transformers import AutoTokenizer
directory = base / 'download'
assert hashlib.sha256((directory / 'tokenizer.json').read_bytes()).hexdigest() == TOKENIZER_SHA256, 'download/tokenizer.json is not the pinned one'
tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
FILES = ['apps/mesh-peer/src/udp_link.rs', 'crates/mesh-engine/src/allreduce.rs', 'crates/mesh-engine/src/qwen36/ring.rs', 'crates/mesh-engine/src/qwen36.rs', 'docs/optional-features.md', 'cloud-pilot/pilot.py', 'README.md',
         'crates/mesh-engine/src/pool.rs', 'docs/adr/0102-the-real-nemotron-h-model-in-rust-checked-against-the-models-own-code.md']
long_ids = []
for path in FILES:
    long_ids += tokenizer.encode(Path(path).read_text(encoding='utf-8'), add_special_tokens=False)
    if len(long_ids) >= 32000:
        break
assert len(long_ids) >= 32000, len(long_ids)

stop = by_name['default-long']['stop']
short, four = by_name['default-chatcode']['prompt'], by_name['default-long']['prompt']
sixteen, thirty_two = long_ids[:16000], long_ids[:32000]
WHOLE = dict(split_from=262144)
# PERF-270: the 8-bit cache, leaving small weights out, and everything together with the 4-bit wire
EIGHT = dict(cache='int8')
ALL = dict(cache='int8', leave_out=1e-3, wire='int4')


def one(name, prompt, tokens=64, **more):
    return dict(name=name, prompt=prompt, tokens=tokens, stop=stop, **more)


scenarios = [one('warm-up', short)]
for i, wire in enumerate(('q8', 'int4', 'int4', 'q8')):
    scenarios.append(one('write-short-%s-%d' % (wire, i), short, wire=wire, **gigabit))
for i, wire in enumerate(('q8', 'int4', 'int4', 'q8')):
    scenarios.append(one('write-4k-%s-%d' % (wire, i), four, wire=wire, **gigabit))
scenarios.append(one('write-4k-split-from-0', four, split_from=0, **gigabit))
for i, (name, more) in enumerate((('whole', WHOLE), ('split', {}), ('split-int4', dict(wire='int4')), ('cache8', EIGHT), ('all', ALL), ('all', ALL), ('cache8', EIGHT), ('split', {}), ('whole', WHOLE))):
    scenarios.append(one('gig-16k-%s-%d' % (name, i), sixteen, **more, **gigabit))
scenarios.append(one('fast-32k-split', thirty_two))
scenarios.append(one('fast-32k-all', thirty_two, **ALL))
scenarios.append(one('fast-32k-whole', thirty_two, **WHOLE))
assert len(scenarios) <= 40
(base / 'scenarios.json').write_text(json.dumps(scenarios), encoding='utf-8')
print(len(scenarios), [s['name'] for s in scenarios])
print('prompt tokens', len(short), len(four), len(sixteen), len(thirty_two))
