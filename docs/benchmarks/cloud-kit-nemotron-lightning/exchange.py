"""The scenarios of the EXCHANGE experiment on the 16-node ring of Nemotron 3.5 Lightning (PERF-228): what the links' retransmissions cost, and what the size of a message does to a step of the exchange.

Why. In the passes of the real ring 3 to 12 percent of the datagrams are sent again (PERF-215, 218, 220, 221, 226) while in the exchange step alone, with no compute between the swaps, 0.07 percent are (PERF-220): the acknowledgement of a
message rides on the partner's NEXT message on that link, a layer later (300 to 400 microseconds in a pass of one row), and the timeout (the measured time of an acknowledgement plus four deviations, never under 300 microseconds) is
passed by a layer that is a little slower than usual. A copy of a message that arrived costs the sender a system call and the receiver a decryption and an acknowledgement alone, in the exchange of a ring where every node waits for
the slowest. Three minimum timeouts, 300 (the links' own), 1,000 and 3,000 microseconds, on the same nodes in the same run, every cell in the order A B C C B A (the network's level moves between runs and inside one, PERF-220):

  five cells (chat with no drafts, with 1 draft and with 4 drafts: 1, 2 and 5 rows a pass; code with no drafts and with 1 draft), 6 scenarios each, `<prompt>-t<micros>-<plain|mtpN>-<1|2>`, 128 tokens each, the base's integer stack on the FP16 wire.

And the step alone (`ping`, the exchange of both sides at once with the partners at distance 1 and 8, no model pass): the sizes of a message from 64 to 10,752 bytes in two orders (a drift of the network shows as a difference), the same
5,376-byte message cut into datagrams of 2,688 and of 1,344 bytes, and two minimum timeouts (300 and 3,000 microseconds, A B B A) on the step alone.

The timeout changes no token: every scenario of a prompt must give the tokens of the prompt's first plain scenario.
Run from the repository root with the Python that has `tokenizers`: python .local-lab/nemotron-lightning/exchange.py  (writes scenarios.json beside it and prints the sha256)."""
import hashlib
import json
from pathlib import Path

import prompts

base = Path('.local-lab/nemotron-lightning')
GENERATE = 128
PROMPTS = ('chatsky', 'code')
CELLS = (('chatsky', 0), ('chatsky', 1), ('chatsky', 4), ('code', 0), ('code', 1))      # (prompt, drafts): 30 scenarios and 8 of the step alone are under the launcher's limit of 40
ARMS = (300, 1000, 3000)
ORDER = (300, 1000, 3000, 3000, 1000, 300)               # A B C C B A
SIZES = [64, 1344, 2688, 4096, 5376, 6144, 8192, 10752]


def ping(name, sizes, count=3000, **fields):
    return dict(name=name, prompt=[1], tokens=1, wire='f16', int='base', ping=dict(bytes=sizes, count=count), **fields)


def scenarios():
    tk = prompts.tokenizer()
    ids = {name: prompts.prompt_ids(tk, name, text, tokens) for name, text, tokens in prompts.PROMPTS if name in PROMPTS}
    out = []
    for prompt, depth in CELLS:
        seen = {}
        for arm in ORDER:
            seen[arm] = seen.get(arm, 0) + 1
            name = '%s-t%d-%s-%d' % (prompt, arm, 'plain' if depth == 0 else 'mtp%d' % depth, seen[arm])
            s = dict(name=name, prompt=ids[prompt], tokens=GENERATE, wire='f16', int='base', rto_min_us=arm)
            if depth:
                s['mtp'] = dict(depth=depth)
            out.append(s)
    out.append(ping('ping-sizes-up', SIZES))
    out.append(ping('ping-sizes-down', SIZES[::-1]))
    out.append(ping('ping-split-2688', [2688, 5376, 10752], datagram=2688))
    out.append(ping('ping-split-1344', [1344, 5376], datagram=1344))
    for name, micros in (('ping-t300-1', 300), ('ping-t3000-1', 3000), ('ping-t3000-2', 3000), ('ping-t300-2', 300)):
        out.append(ping(name, [64, 5376, 10752], count=5000, rto_min_us=micros))
    return out


def write():
    data = json.dumps(scenarios(), separators=(',', ':')).encode()
    (base / 'scenarios.json').write_bytes(data)
    return hashlib.sha256(data).hexdigest(), len(data)


if __name__ == '__main__':
    digest, size = write()
    print('scenarios.json', size, 'bytes, sha256', digest)
    for s in json.loads((base / 'scenarios.json').read_text()):
        print(' ', s['name'], len(s['prompt']), 'prompt tokens,', s['tokens'], 'to generate, rto_min_us', s.get('rto_min_us', '-'), 'datagram', s.get('datagram', '-'), s.get('mtp', ''), ('ping %s' % s['ping']['bytes']) if s.get('ping') else '')
