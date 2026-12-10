"""The scenarios of the ROUTER experiment on the 16-node ring of Nemotron 3.5 Lightning (PERF-227): the experts' router (128 x 2688 f32 weights a layer and row, on every node) computed by the loop of before (`router` generic) against the
AVX2 loop with the same bits (`router` auto), on the same nodes in the same run, every pair in the order A B B A (the network's level moves between runs and inside one, PERF-220).

Two prompts of PERF-225 (a chat question, source code), 128 tokens each, the base's integer stack on the FP16 wire, no drafts and the draft layer's drafts of 1, 2 and 4 tokens (2, 3 and 5 rows a pass), the settings of the run (dense 2 threads,
experts one after the other). Names are `<prompt>-<g|a>-<plain|mtpN>-<1|2>`: g the generic router, a the AVX2 one; every scenario of a prompt must give the tokens of the prompt's first generic plain scenario.
Run from the repository root: python .local-lab/nemotron-lightning/router.py  (writes scenarios.json beside it and prints the sha256)."""
import hashlib
import json
from pathlib import Path

import prompts

base = Path('.local-lab/nemotron-lightning')
GENERATE = 128
PROMPTS = ('chatsky', 'code')
DEPTHS = (0, 1, 2, 4)
ROUTER = {'g': 'generic', 'a': 'auto'}


def scenarios():
    tk = prompts.tokenizer()
    ids = {name: prompts.prompt_ids(tk, name, text, tokens) for name, text, tokens in prompts.PROMPTS if name in PROMPTS}
    out = []
    for prompt in PROMPTS:
        for depth in DEPTHS:
            for variant, rep in (('g', 1), ('a', 1), ('a', 2), ('g', 2)):            # A B B A
                name = '%s-%s-%s-%d' % (prompt, variant, 'plain' if depth == 0 else 'mtp%d' % depth, rep)
                s = dict(name=name, prompt=ids[prompt], tokens=GENERATE, wire='f16', int='base', router=ROUTER[variant])
                if depth:
                    s['mtp'] = dict(depth=depth)
                out.append(s)
    return out


def write():
    data = json.dumps(scenarios(), separators=(',', ':')).encode()
    (base / 'scenarios.json').write_bytes(data)
    return hashlib.sha256(data).hexdigest(), len(data)


if __name__ == '__main__':
    digest, size = write()
    print('scenarios.json', size, 'bytes, sha256', digest)
    for s in json.loads((base / 'scenarios.json').read_text()):
        print(' ', s['name'], len(s['prompt']), 'prompt tokens,', s['tokens'], 'to generate, router', s['router'], s.get('mtp', ''))
