"""The scenarios of the ROWS experiment on the 16-node ring of Nemotron 3.5 Lightning (PERF-226): what the threads of a node do to the cost of a verification pass of several rows (the limit to 70 tokens a second after PERF-225: five rows took 50 ms
against 18.8 for one, with the experts of a layer one after the other on one thread, 18.2 of the 30.5 ms of compute at five rows).

Three prompts of PERF-225 (a chat question, source code, prose), 128 tokens each, the base's integer stack on the FP16 wire, the draft layer's drafts of 1, 2 and 4 tokens (2, 3 and 5 rows a pass) and no drafts, in three thread settings:
  a  the PERF-225 setting: the dense layers on 2 threads, the experts of a layer one after the other (`expert_parallel` 1)   -- the control
  b  the same dense threads, the experts of a layer shared among 2 threads (from 2 rows on; one row is as in a)
  c  the dense layers on 4 threads (the node's 4 vCPUs) and the experts of a layer shared among 4 threads
The bits are the same in every setting (every scenario of a prompt must give the tokens of the prompt's `a-plain`); the settings are alternated inside each depth so that a slow stretch of network does not fall on one of them, and the first
scenarios are repeated at the end (the first pass of a process is cold).
Run from the repository root: python .local-lab/nemotron-lightning/rows.py  (writes scenarios.json beside it, keeping the PERF-225 list as scenarios-perf225.json, and prints the sha256)."""
import hashlib
import json
from pathlib import Path

import prompts

base = Path('.local-lab/nemotron-lightning')
GENERATE = 128
PROMPTS = ('chatsky', 'code', 'prose')
DEPTHS = (1, 2, 4)
CONFIGS = {
    'a': dict(threads=dict(dense=2, experts=1), expert_parallel=1),
    'b': dict(threads=dict(dense=2, experts=1), expert_parallel=2),
    'c': dict(threads=dict(dense=4, experts=1), expert_parallel=4),
}


def scenarios():
    tk = prompts.tokenizer()
    ids = {name: prompts.prompt_ids(tk, name, text, tokens) for name, text, tokens in prompts.PROMPTS if name in PROMPTS}

    def one(prompt, config, depth, suffix=''):
        name = '%s-%s-%s%s' % (prompt, config, 'plain' if depth == 0 else 'mtp%d' % depth, suffix)
        s = dict(name=name, prompt=ids[prompt], tokens=GENERATE, wire='f16', int='base', **CONFIGS[config])
        if depth:
            s['mtp'] = dict(depth=depth)
        return s

    out = []
    for prompt in PROMPTS:
        out.append(one(prompt, 'a', 0))
        out.append(one(prompt, 'c', 0))
        for depth in DEPTHS:
            for config in 'abc':
                out.append(one(prompt, config, depth))
    out.append(one('chatsky', 'a', 4, '-again'))
    out.append(one('chatsky', 'c', 4, '-again'))
    out.append(one('chatsky', 'a', 0, '-again'))
    return out


def write():
    data = json.dumps(scenarios(), separators=(',', ':')).encode()
    (base / 'scenarios.json').write_bytes(data)
    return hashlib.sha256(data).hexdigest(), len(data)


if __name__ == '__main__':
    digest, size = write()
    print('scenarios.json', size, 'bytes, sha256', digest)
    for s in json.loads((base / 'scenarios.json').read_text()):
        print(' ', s['name'], len(s['prompt']), 'prompt tokens,', s['tokens'], 'to generate,', s['threads'], 'ep', s['expert_parallel'], s.get('mtp', ''))
