"""The prompts of the Lightning draft-layer measurement: real text of four kinds (two chat questions in the model's chat format, source code of this repository twice, prose of this repository twice), as TEXT: the node's program
tokenizes them with the checkpoint's own `tokenizer.json` (verified against the pinned hash) and cuts each to its first `prompt_tokens` tokens; the model then continues each greedily by 128 tokens, which is the truth the draft layer is scored on.
The chat format is the one of the Nemotron 3 family (`<|im_start|>` roles, the assistant turn opened with `<think>`): an approximation of Lightning's own chat template (not read), enough to put the model in its chat mode.
Run from the repository root: python .local-lab/nemotron-mtp/prompts.py  (writes prompts.json beside it and prints its sha256; with the `tokenizers` package it also checks that every text has the tokens asked, with the Nano's tokenizer
as a stand-in: the two files differ by one byte)."""
import hashlib
import json
from pathlib import Path

base = Path('.local-lab/nemotron-mtp')
NANO_TOKENIZER = Path('.local-lab/nemotron-ring/tokenizer/tokenizer.json')


def chat(question):
    return '<|im_start|>system\n<|im_end|>\n<|im_start|>user\n' + question + '<|im_end|>\n<|im_start|>assistant\n<think>\n'


GENERATE = 128
# (name, text, tokens of the prompt or None for the whole text)
PROMPTS = [
    ('chat-sky', chat('Explain in two or three sentences why the sky is blue, then say what changes at sunset.'), None),
    ('chat-code', chat('Write a Rust function that merges two sorted vectors of u32 into one sorted vector, then explain its cost.'), None),
    ('code-allreduce', Path('crates/mesh-engine/src/allreduce.rs').read_text(encoding='utf-8')[:5000], 300),
    ('code-mamba2', Path('crates/mesh-engine/src/mamba2.rs').read_text(encoding='utf-8')[:5000], 400),
    ('prose-adr0102', Path('docs/adr/0102-the-real-nemotron-h-model-in-rust-checked-against-the-models-own-code.md').read_text(encoding='utf-8')[:6000], 600),
    ('prose-adr0101', Path('docs/adr/0101-seventy-tokens-a-second-for-one-user-on-ordinary-pcs-with-the-hybrid.md').read_text(encoding='utf-8')[:6000], 600),
]


def prompts():
    out = []
    for name, text, tokens in PROMPTS:
        item = dict(name=name, text=text, tokens=GENERATE)
        if tokens is not None:
            item['prompt_tokens'] = tokens
        out.append(item)
    return out


if __name__ == '__main__':
    items = prompts()
    try:
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(str(NANO_TOKENIZER))
        for item in items:
            n = len(tk.encode(item['text']).ids)
            assert n >= item.get('prompt_tokens', 1), '%s: the text has %d tokens, %d asked' % (item['name'], n, item['prompt_tokens'])
            print('  %-16s %5d tokens in the text, %s' % (item['name'], n, item.get('prompt_tokens', 'all')))
    except ImportError:
        print('(the tokenizers package is not here: the token counts are not checked)')
    data = json.dumps(items, sort_keys=True).encode('utf-8')
    (base / 'prompts.json').write_bytes(data)
    print('prompts.json', len(data), 'bytes, sha256', hashlib.sha256(data).hexdigest())
