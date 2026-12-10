"""The scenarios of the 8-BIT WIRE SPEED experiment on the 16-node ring of Nemotron 3 Nano (2026-11-26): FP16 against the 8-bit wire (`"wire": "q8"`, a row of 2,688 values in 2,772 bytes against 5,376) on the same nodes, with
and without the emulated 1 Gbit/s card (`LinkLimit`). The quality of the 8-bit wire is PERF-236; the speed was derived (about 53 tokens a second against 41 at 1 Gbit/s, docs/research/gigabit-lan.md) and not measured.

Each configuration is run as the step alone (`ping`: messages of 2,772 and 5,376 bytes, the partners at index distance 1 and 8) and as short passes (chat and code, 128 tokens, no drafts), in the order A B C D E F then
F E D C B A on the same nodes (the prefix is the configuration, the suffix its wire: `f` FP16, `q` 8 bits):
  vpcf / vpcq  no card, datagrams of 8,192 bytes at least 2 a message (the packaging of the private network, PERF-229: a row in 2 datagrams on the FP16 wire, in 1 on the 8-bit wire, under the 4,096 bytes where a message is cut)
  g1f / g1q    1 Gbit/s, MTU 1,500, datagrams of 1,436 bytes of payload, at least 2 a message: a row in 4 datagrams on the FP16 wire, 2 on the 8-bit wire
  swf / swq    the same with a store-and-forward switch (one more frame time a message): an office's LAN
The tokens do not depend on the card or the cut, they do depend on the wire (the 8-bit wire is another approximation of the messages): the summary checks the first and shows the second.
Run from the repository root with the Python that has `tokenizers`: python .local-lab/nemotron-nano/lan_wire.py  (writes scenarios.json beside it and prints the sha256)."""
import hashlib
import json
from pathlib import Path

try:
    import prompts
except ModuleNotFoundError:      # no `tokenizers` on this PC: the prompts' ids are then the ones the kit's scenarios.json already holds (the same prompts, the same ids)
    prompts = None

base = Path('.local-lab/nemotron-nano')
GENERATE = 128
SIZES = [2772, 5376]
private network = dict(datagram=8192, min_datagrams=2, link=dict(mbps=0))
GIGABIT = dict(datagram=1436, min_datagrams=2, link=dict(mbps=1000, mtu=1500, switch=False))
SWITCH = dict(datagram=1436, min_datagrams=2, link=dict(mbps=1000, mtu=1500, switch=True))
CONFIGS = {
    'vpcf': dict(wire='f16', **private network), 'vpcq': dict(wire='q8', **private network),
    'g1f': dict(wire='f16', **GIGABIT), 'g1q': dict(wire='q8', **GIGABIT),
    'swf': dict(wire='f16', **SWITCH), 'swq': dict(wire='q8', **SWITCH),
}
ORDER = list(CONFIGS) + list(CONFIGS)[::-1]


def prompt_ids():
    if prompts is not None:
        tk = prompts.tokenizer()
        return {name: prompts.prompt_ids(tk, name, text, tokens) for name, text, tokens in prompts.PROMPTS if name in ('chatsky', 'code')}
    old = json.loads((base / 'scenarios.json').read_text())
    return {p: next(s['prompt'] for s in old if s['name'].startswith(p + '-')) for p in ('chatsky', 'code')}


def scenarios():
    ids = prompt_ids()
    out, seen = [], {}
    for cfg in ORDER:
        seen[cfg] = seen.get(cfg, 0) + 1
        run = seen[cfg]
        # the step alone swaps values on the FP16 form: a message of 2,772 bytes (the 8-bit row) and of 5,376 (the FP16 row), whatever the configuration's wire
        out.append(dict(name='ping-%s-%d' % (cfg, run), prompt=[1], tokens=1, int='base', ping=dict(bytes=SIZES, count=2000), **CONFIGS[cfg]))
        # the code prompt (300 tokens, a long prefill) only in the first run of a configuration: the run's length is the lease's
        for prompt in ('chatsky', 'code') if run == 1 else ('chatsky',):
            out.append(dict(name='%s-%s-%d' % (prompt, cfg, run), prompt=ids[prompt], tokens=GENERATE, int='base', **CONFIGS[cfg]))
    return out


def write():
    data = json.dumps(scenarios(), separators=(',', ':')).encode()
    (base / 'scenarios.json').write_bytes(data)
    return hashlib.sha256(data).hexdigest(), len(data)


if __name__ == '__main__':
    digest, size = write()
    print('scenarios.json', size, 'bytes, sha256', digest)
    for s in json.loads((base / 'scenarios.json').read_text()):
        print(' ', s['name'], s['wire'], len(s['prompt']), 'prompt tokens,', s['tokens'], 'to generate,', 'datagram', s['datagram'], 'min', s['min_datagrams'], 'link', s['link'], 'ping %s' % s['ping']['bytes'] if s.get('ping') else '')
