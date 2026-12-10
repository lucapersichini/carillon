"""The scenarios of the LAYERS experiment on the 16-node ring of Nemotron 3.5 Lightning (PERF-230): where the compute of a pass goes, layer by layer, and what two exact changes to the layer of experts give on the real ring.

Why. The compute of a pass of one row is 8.3 ms of 15.8 (PERF-229) and the experts' layers are 4.4 of it (23 layers, 189 microseconds each on average, the cheapest 162 and the dearest 227). Looking inside a layer of experts on the node bench
(this laptop, cold, random weights) the router, 128 rows of 2,688 f32 (1.38 MB, the same on every node, read cold by every node at every layer), took 97 to 122 microseconds against 46 when the router was already in cache, and the
choice of the 6 experts by sorting all 128 took 16 to 19. Two changes, the same bits (tested): the choice by selecting the best 6 and sorting only those (7 microseconds less on the bench), and the router of the NEXT layer of experts
read into the caches during the exchange of the layer before (`router_ahead`, on by default, half of it by a parked worker and half by the node's own thread between two polls of the socket, like the other weights the read-ahead
reads). The node now also times the phases of every layer of experts (the norm, the router, the choice, the rounding of the input, the shared expert, the routed ones: `moe_phases_us` in a scenario's result).

In the pass (the base's integer stack on the FP16 wire, 128 tokens, the launcher's two datagrams a message, every cell in the order A B B A on the same nodes, `router_ahead` a field of the scenario): the arms are `ahead` (the router read
during the exchange, the node's default) and `before` (not read: the way before PERF-230). Cells: chat and code with no drafts (1 row) and with 1 draft of the draft layer (2 rows). Names are
`<prompt>-<plain|mtpN>-<ahead|before>-<1|2>`. The change moves no token: every scenario of a cell must give the tokens of the cell's first. The comparison that decides is the experts' compute a pass (`per_pass_ms.moe.compute`, the
sum of 23 layers of every pass, so a few microseconds a layer show) and the pass itself; the phases say where a layer of experts spends its time with the REAL weights (91 percent zero neurons), which the laptop's random weights cannot.
Run from the repository root with the Python that has `tokenizers`: python .local-lab/nemotron-lightning/layers.py  (writes scenarios.json beside it and prints the sha256)."""
import hashlib
import json
from pathlib import Path

import prompts

base = Path('.local-lab/nemotron-lightning')
GENERATE = 128
ORDER = (True, False, False, True)                          # A B B A: router read during the exchange (ahead), not (before), before, ahead
CELLS = (('chatsky', 0), ('code', 0), ('chatsky', 1), ('code', 1))        # (prompt, the drafts of the draft layer)


def scenarios():
    tk = prompts.tokenizer()
    ids = {name: prompts.prompt_ids(tk, name, text, tokens) for name, text, tokens in prompts.PROMPTS if name in ('chatsky', 'code')}
    out = []
    for prompt, depth in CELLS:
        seen = {}
        for ahead in ORDER:
            arm = 'ahead' if ahead else 'before'
            seen[arm] = seen.get(arm, 0) + 1
            s = dict(name='%s-%s-%s-%d' % (prompt, 'plain' if depth == 0 else 'mtp%d' % depth, arm, seen[arm]), prompt=ids[prompt], tokens=GENERATE, wire='f16', int='base', router_ahead=ahead)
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
    listed = json.loads((base / 'scenarios.json').read_text())
    print(len(listed), 'scenarios')
    for s in listed:
        print(' ', s['name'], len(s['prompt']), 'prompt tokens,', s['tokens'], 'to generate, router_ahead', s['router_ahead'], s.get('mtp', ''))
