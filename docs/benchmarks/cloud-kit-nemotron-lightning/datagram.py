"""The scenarios of the DATAGRAM experiment on the 16-node ring of Nemotron 3.5 Lightning (PERF-229): how a message of a step of the exchange is cut into datagrams, in the pass and in the step alone, and where the time of a step goes.

Why. PERF-228 measured the step alone on the real ring: 19.1 microseconds for a tiny message, about 1.2 a KB up to 4 KB, but the message of one row (5,376 bytes) 30.0, 4.4 above the same bytes cut into two datagrams of 2,688
(25.6), and 8,192 bytes 39.9. A pass of one row has 208 steps, so the cut would be worth about 0.9 ms (derived, not measured in a pass). A link holds 8 unacknowledged datagrams and the acknowledgements ride on the next messages, so a
swap of 8 or more datagrams waits for a retransmission (PERF-228, loopback): the cut has to keep a message at 7 datagrams or fewer. The node also logs the time of every swap by its place in the butterfly (`exchange_steps`), to tell the
lateness between the nodes (the first swap after a layer's compute) from the network's own time (the later ones).

In the pass (the base's integer stack on the FP16 wire, 128 tokens, every cell in the order A B C C B A on the same nodes, the datagram payload `datagram` a field of the scenario): the control is the run's own 8,192 bytes
(a one-row message is one datagram, 5,376 + 2 bytes), the others cut it in halves or quarters:
  chat and code with no drafts (1 row, 5,376 bytes a message): 8192 / 2692 (two datagrams of a row's half) / 4096;
  chat with 1 draft (2 rows, 10,752): 8192 / 5380 (halves) / 2692 (quarters);
  chat with 4 drafts (5 rows, 26,880): 8192 (4 datagrams) / 6724 (4 equal ones) / 5380 (5).
Names are `<prompt>-d<bytes>-<plain|mtpN>-<1|2>`. And the step alone (`ping`, no model pass): messages of 1, 2, 3 and 5 rows against datagram payloads of 2,048 to 8,192 bytes (the largest the private network carries whole: its MTU is 9,001),
two of them again at the end (a drift shows). The cut changes no token: every scenario of a prompt must give the tokens of the prompt's first plain scenario.
Run from the repository root with the Python that has `tokenizers`: python .local-lab/nemotron-lightning/datagram.py  (writes scenarios.json beside it and prints the sha256)."""
import hashlib
import json
from pathlib import Path

import prompts

base = Path('.local-lab/nemotron-lightning')
GENERATE = 128
ORDER = (0, 1, 2, 2, 1, 0)                                  # A B C C B A: the index of the arm
CELLS = (('chatsky', 0, (8192, 2692, 4096)), ('code', 0, (8192, 2692, 4096)),
         ('chatsky', 1, (8192, 5380, 2692)), ('chatsky', 4, (8192, 6724, 5380)))        # (prompt, drafts, the arms' datagram payloads; never above 8,192: PERF-218's datagram of 30,000 bytes was cut into IP fragments the private network does not carry and the ring collapsed)
PING_SIZES = [5376, 10752, 16128, 26880]                    # 1, 2, 3 and 5 rows of 2,688 FP16 values
PING_PAYLOADS = (2048, 2688, 3584, 4096, 5376, 6720, 8192)
PING_AGAIN = (8192, 2688)


def ping(name, payload):
    return dict(name=name, prompt=[1], tokens=1, wire='f16', int='base', datagram=payload, ping=dict(bytes=PING_SIZES, count=2000))


def scenarios():
    tk = prompts.tokenizer()
    ids = {name: prompts.prompt_ids(tk, name, text, tokens) for name, text, tokens in prompts.PROMPTS if name in ('chatsky', 'code')}
    out = []
    for prompt, depth, arms in CELLS:
        seen = {}
        for index in ORDER:
            payload = arms[index]
            seen[payload] = seen.get(payload, 0) + 1
            s = dict(name='%s-d%d-%s-%d' % (prompt, payload, 'plain' if depth == 0 else 'mtp%d' % depth, seen[payload]), prompt=ids[prompt], tokens=GENERATE, wire='f16', int='base', datagram=payload)
            if depth:
                s['mtp'] = dict(depth=depth)
            out.append(s)
    for payload in PING_PAYLOADS:
        out.append(ping('ping-d%d' % payload, payload))
    for payload in PING_AGAIN:
        out.append(ping('ping-d%d-again' % payload, payload))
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
        print(' ', s['name'], len(s['prompt']), 'prompt tokens,', s['tokens'], 'to generate, datagram', s['datagram'], s.get('mtp', ''), ('ping %s' % s['ping']['bytes']) if s.get('ping') else '')
