"""The scenarios of the 1 GBIT/S LAN EXPERIMENT on the 16-node ring of Nemotron 3 Nano (PERF-234): the cloud cluster made to behave like an office LAN by the emulated network card of every node (`LinkLimit`, the scenario field `link`).

Why. The product is meant for the gigabit Ethernet that companies have; the cloud's 25 Gbit/s hides what a step of 5,376 bytes costs there (docs/research/gigabit-lan.md). Each configuration below is run as the step alone
(`ping`: 2,688 / 5,376 / 10,752 bytes, the partners at index distance 1 and 8) and as two short passes (chat and code, 128 tokens, no drafts: the Nano has none), in the order A B C D E F then F E D C B A on the same nodes:
  vpc    no card, datagrams of 8,192 bytes at least 2 a message (the packaging of the private network, PERF-229): the control
  g1     1 Gbit/s, MTU 1,500, datagrams of 1,436 bytes of payload, at least 2 a message (4 a row): what a LAN needs
  g1sw   the same with a store-and-forward switch (one more frame time a message)
  g1one  1 Gbit/s, MTU 1,500, ONE datagram a message (8,192 payload, no cut): the kernel of a real LAN would fragment it; here its fragments' wire time is counted, the private network sends it whole
  g1two  1 Gbit/s, MTU 1,500, two datagrams of 2,692 bytes a row
  g10    10 Gbit/s, MTU 1,500, the packaging of g1: what a faster LAN would give
The tokens do not depend on any of them (the summary checks it).
Run from the repository root with the Python that has `tokenizers`: python .local-lab/nemotron-nano/lan.py  (writes scenarios.json beside it and prints the sha256)."""
import hashlib
import json
from pathlib import Path

try:
    import prompts
except ModuleNotFoundError:      # no `tokenizers` on this PC: the prompts' ids are then the ones the kit's scenarios.json already holds (the same prompts, the same ids)
    prompts = None

base = Path('.local-lab/nemotron-nano')
GENERATE = 128
SIZES = [2688, 5376, 10752]
CONFIGS = {
    'vpc': dict(datagram=8192, min_datagrams=2, link=dict(mbps=0)),
    'g1': dict(datagram=1436, min_datagrams=2, link=dict(mbps=1000, mtu=1500, switch=False)),
    'g1sw': dict(datagram=1436, min_datagrams=2, link=dict(mbps=1000, mtu=1500, switch=True)),
    'g1one': dict(datagram=8192, min_datagrams=1, link=dict(mbps=1000, mtu=1500, switch=False)),
    'g1two': dict(datagram=2692, min_datagrams=2, link=dict(mbps=1000, mtu=1500, switch=False)),
    'g10': dict(datagram=1436, min_datagrams=2, link=dict(mbps=10000, mtu=1500, switch=False)),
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
        out.append(dict(name='ping-%s-%d' % (cfg, run), prompt=[1], tokens=1, wire='f16', int='base', ping=dict(bytes=SIZES, count=2000), **CONFIGS[cfg]))
        # the code prompt (300 tokens, a long prefill) only in the first run of a configuration: the run's length is the lease's
        for prompt in ('chatsky', 'code') if run == 1 else ('chatsky',):
            out.append(dict(name='%s-%s-%d' % (prompt, cfg, run), prompt=ids[prompt], tokens=GENERATE, wire='f16', int='base', **CONFIGS[cfg]))
    return out


def write():
    data = json.dumps(scenarios(), separators=(',', ':')).encode()
    (base / 'scenarios.json').write_bytes(data)
    return hashlib.sha256(data).hexdigest(), len(data)


if __name__ == '__main__':
    digest, size = write()
    print('scenarios.json', size, 'bytes, sha256', digest)
    for s in json.loads((base / 'scenarios.json').read_text()):
        print(' ', s['name'], len(s['prompt']), 'prompt tokens,', s['tokens'], 'to generate,', 'datagram', s['datagram'], 'min', s['min_datagrams'], 'link', s['link'], 'ping %s' % s['ping']['bytes'] if s.get('ping') else '')
