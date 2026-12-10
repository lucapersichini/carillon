"""The scenarios of the ring launch: real text through the model's own tokenizer (the pinned `tokenizer.json`), as token ids the nodes take (`nemotron-ring-node --scenarios`).

Three prompts of different kinds and lengths, the context the attention layers read growing with them: a short question, source code (this repository's own, 300 tokens) and prose (an ADR of the repository, 900 tokens).
Each runs on the BF16 share with the FP32 wire (the ring's reference), the BF16 share with the FP16 wire (the wire's effect on the real model), and then on the integer stack of the base with the FP16 wire (the product), a greedy
continuation of 64 / 64 / 48 tokens. The BF16 scenarios come first: the integer stack is put on the share in place and stays. One scenario is run twice (the first pass of a process is cold).
Run from the repository root: python .local-lab/nemotron-ring/prompts.py  (writes scenarios.json beside it and prints the sha256)."""
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

base = Path('.local-lab/nemotron-ring')
TOKENIZER = base / 'tokenizer' / 'tokenizer.json'

CHAT = 'Explain in two or three sentences why the sky is blue, then say what changes at sunset.'
CODE_FILE = Path('crates/mesh-engine/src/allreduce.rs')
PROSE_FILE = Path('docs/adr/0102-the-real-nemotron-h-model-in-rust-checked-against-the-models-own-code.md')
# (name, text builder, tokens of the prompt, tokens to generate)
PROMPTS = [('chat', None, None, 64), ('code', CODE_FILE, 300, 64), ('prose', PROSE_FILE, 900, 48)]


def tokenizer():
    return Tokenizer.from_file(str(TOKENIZER))


def prompt_ids(tk, name, source, tokens):
    text = CHAT if source is None else source.read_text(encoding='utf-8')
    ids = tk.encode(text).ids
    if tokens is not None:
        assert len(ids) >= tokens, 'the text of %s has %d tokens, %d asked' % (name, len(ids), tokens)
        ids = ids[:tokens]
    assert ids and max(ids) < 131072 and min(ids) >= 0
    return ids


DRAFT_COST = dict(fixed_ms=30.0, per_row_ms=6.0)      # the cost of a pass the drafter weighs the guesses by (the base's derived 26 to 38 ms a pass and 6 to 8 ms a row; PERF-202/208): wrong figures cost guesses, never a token


def scenarios():
    tk = tokenizer()
    ids = {name: (prompt_ids(tk, name, source, tokens), generate) for name, source, tokens, generate in PROMPTS}
    out = []
    for name, (prompt, generate) in ids.items():                    # the BF16 share first
        out.append(dict(name='%s-bf16-f32' % name, prompt=prompt, tokens=generate, wire='f32', int='none'))
        out.append(dict(name='%s-bf16-f16' % name, prompt=prompt, tokens=generate, wire='f16', int='none'))
    for name, (prompt, generate) in ids.items():                    # then the base's integer stack, a token a pass
        out.append(dict(name='%s-base-f16' % name, prompt=prompt, tokens=generate, wire='f16', int='base'))
    for name, (prompt, generate) in ids.items():                    # and with guesses: 4 and 8 rows a pass
        for rows in (4, 8):
            out.append(dict(name='%s-base-f16-d%d' % (name, rows), prompt=prompt, tokens=generate, wire='f16', int='base', draft=dict(rows=rows, **DRAFT_COST)))
    prompt, generate = ids['chat']
    out.append(dict(name='chat-base-f16-again', prompt=prompt, tokens=generate, wire='f16', int='base'))
    return out


def write():
    data = json.dumps(scenarios(), separators=(',', ':')).encode()
    (base / 'scenarios.json').write_bytes(data)
    return hashlib.sha256(data).hexdigest(), len(data)


if __name__ == '__main__':
    digest, size = write()
    print('scenarios.json', size, 'bytes, sha256', digest)
    for s in json.loads((base / 'scenarios.json').read_text()):
        print(' ', s['name'], len(s['prompt']), 'prompt tokens,', s['tokens'], 'to generate,', s['wire'], s['int'])
