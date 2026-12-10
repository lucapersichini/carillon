"""The scenarios of the FAN-OUT experiment on the 16-node ring of Nemotron 3.5 Lightning (PERF-233): what one more message in the same round costs, to tell whether ONE round to every node (an all-to-all, 52 rounds a token)
could beat the butterfly's four steps a layer (208 steps a token).

Why. An exact ring needs at least one all-to-all per layer (docs/research/fewer-exchanges-per-token.md), and the butterfly spends 4 steps on it. A round to all 15 other nodes sends 15 messages; if each extra message in the
round costs far less than a step of its own (30 microseconds), one round of 15 would be cheaper than 4 steps. The ring has links to 4 partners only (index distances 1, 2, 4, 8), so the experiment measures the round with
1, 2, 3 and 4 of them and extrapolates the cost of one more message. The step alone, no model pass: the FP16 message of 1 row (5,376 bytes), half a row and 2 rows to the first `fan` of the partners at once, then theirs
back (`UdpExchange::fan_f16`), in the order A B C D D C B A of the fan sizes on the same nodes; plus four short passes (chat and code with no drafts, chat with 1 draft) that carry the Mamba-2 and experts' phase timers on
the real weights.
Run from the repository root with the Python that has `tokenizers`: python .local-lab/nemotron-lightning/fan.py  (writes scenarios.json beside it and prints the sha256)."""
import hashlib
import json
from pathlib import Path

import prompts

base = Path('.local-lab/nemotron-lightning')
GENERATE = 128
SIZES = [5376, 2688, 10752]
FANS = (1, 2, 3, 4)
ORDER = FANS + FANS[::-1]


def ping(name, fan):
    return dict(name=name, prompt=[1], tokens=1, wire='f16', int='base', ping=dict(bytes=SIZES, count=2000, fan=fan))


def scenarios():
    tk = prompts.tokenizer()
    ids = {name: prompts.prompt_ids(tk, name, text, tokens) for name, text, tokens in prompts.PROMPTS if name in ('chatsky', 'code')}
    out = []
    seen = {}
    for fan in ORDER:
        seen[fan] = seen.get(fan, 0) + 1
        out.append(ping('ping-fan%d-%d' % (fan, seen[fan]), fan))
    for name, prompt, depth in (('chatsky-plain-1', 'chatsky', 0), ('code-plain-1', 'code', 0), ('chatsky-mtp1-1', 'chatsky', 1), ('chatsky-plain-2', 'chatsky', 0)):
        s = dict(name=name, prompt=ids[prompt], tokens=GENERATE, wire='f16', int='base')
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
        print(' ', s['name'], len(s['prompt']), 'prompt tokens,', s['tokens'], 'to generate', ('ping %s fan %d' % (s['ping']['bytes'], s['ping']['fan'])) if s.get('ping') else '', s.get('mtp', ''))
