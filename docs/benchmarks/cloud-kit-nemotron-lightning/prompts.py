"""The scenarios of the 16-node ring of Nemotron 3.5 Lightning: real text through the model's own tokenizer (the pinned `tokenizer.json` of the revision, SHA-256 checked), as token ids the nodes take (`nemotron-ring-node --scenarios`).

Four prompts of different kinds (two chat questions in the Nemotron chat format: an approximation of Lightning's own template, enough to put the model in its chat mode; source code of this repository, 300 tokens; prose of this repository,
600 tokens), each continued by 128 tokens. Per prompt: the BF16 share on the FP32 wire (the reference tokens), the BF16 share with the draft layer's drafts of 3 tokens (the draft layer's own acceptance, no integer stack), then
the integer stack of the base (`IntParts::BASE`) on the FP16 wire, the product: a token a pass, and with the draft layer's drafts of 1, 2, 3 and 4 tokens. The BF16 scenarios come first (the integer stack is put on the share in
place and stays). One scenario is run twice (the first pass of a process is cold). The drafts never change a token: every scenario of a prompt must give the tokens of its plain scenario.
Run from the repository root: python .local-lab/nemotron-lightning/prompts.py  (writes scenarios.json beside it and prints the sha256)."""
import hashlib
import json
from pathlib import Path

from tokenizers import Tokenizer

base = Path('.local-lab/nemotron-lightning')
TOKENIZER = base / 'tokenizer' / 'tokenizer.json'
TOKENIZER_SHA256 = '623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7'      # the Hub's LFS hash of the file at the pinned revision


def chat(question):
    return '<|im_start|>system\n<|im_end|>\n<|im_start|>user\n' + question + '<|im_end|>\n<|im_start|>assistant\n<think>\n'


GENERATE = 128
# (name, text, tokens of the prompt or None for the whole text)
PROMPTS = [
    ('chatsky', chat('Explain in two or three sentences why the sky is blue, then say what changes at sunset.'), None),
    ('chatcode', chat('Write a Rust function that merges two sorted vectors of u32 into one sorted vector, then explain its cost.'), None),
    ('code', Path('crates/mesh-engine/src/allreduce.rs').read_text(encoding='utf-8')[:5000], 300),
    ('prose', Path('docs/adr/0102-the-real-nemotron-h-model-in-rust-checked-against-the-models-own-code.md').read_text(encoding='utf-8')[:6000], 600),
]
DEPTHS = (1, 2, 3, 4)


def tokenizer():
    assert hashlib.sha256(TOKENIZER.read_bytes()).hexdigest() == TOKENIZER_SHA256, 'the tokenizer is not the pinned one'
    return Tokenizer.from_file(str(TOKENIZER))


def prompt_ids(tk, name, text, tokens):
    ids = tk.encode(text).ids
    if tokens is not None:
        assert len(ids) >= tokens, 'the text of %s has %d tokens, %d asked' % (name, len(ids), tokens)
        ids = ids[:tokens]
    assert ids and max(ids) < 131072 and min(ids) >= 0
    return ids


def scenarios():
    tk = tokenizer()
    ids = {name: prompt_ids(tk, name, text, tokens) for name, text, tokens in PROMPTS}
    out = []
    for name, prompt in ids.items():                    # the BF16 share first: the reference tokens, then the draft layer's own acceptance
        out.append(dict(name='%s-bf16-f32' % name, prompt=prompt, tokens=GENERATE, wire='f32', int='none'))
    for name, prompt in ids.items():
        out.append(dict(name='%s-bf16-f16-mtp3' % name, prompt=prompt, tokens=GENERATE, wire='f16', int='none', mtp=dict(depth=3)))
    for name, prompt in ids.items():                    # then the base's integer stack, a token a pass, and with the draft layer's drafts
        out.append(dict(name='%s-base-f16' % name, prompt=prompt, tokens=GENERATE, wire='f16', int='base'))
        for depth in DEPTHS:
            out.append(dict(name='%s-base-f16-mtp%d' % (name, depth), prompt=prompt, tokens=GENERATE, wire='f16', int='base', mtp=dict(depth=depth)))
    out.append(dict(name='chatsky-base-f16-again', prompt=ids['chatsky'], tokens=GENERATE, wire='f16', int='base'))
    return out


def write():
    data = json.dumps(scenarios(), separators=(',', ':')).encode()
    (base / 'scenarios.json').write_bytes(data)
    return hashlib.sha256(data).hexdigest(), len(data)


if __name__ == '__main__':
    digest, size = write()
    print('scenarios.json', size, 'bytes, sha256', digest)
    for s in json.loads((base / 'scenarios.json').read_text()):
        print(' ', s['name'], len(s['prompt']), 'prompt tokens,', s['tokens'], 'to generate,', s['wire'], s['int'], s.get('mtp', ''))
