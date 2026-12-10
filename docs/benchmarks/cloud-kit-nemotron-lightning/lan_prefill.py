"""The scenarios of the FIRST TOKEN experiment on the 16-node ring of Nemotron 3 Nano (2026-11-26): how long a prompt takes to be read, and what part of it the links' window and acknowledgements and the threads change.
PERF-240's records: at an emulated 1 Gbit/s with a switch a prompt costs 14.1 ms a token (3.9 of compute, 10.2 of exchange) where the cable alone would take about 5; a step's long message moves at about a window of 8 datagrams
a round trip (a hypothesis from those figures, to be decided here). One prompt of 1,024 tokens (the kit's chat and code prompts repeated), 32 tokens generated after it (the decode, whose small messages the settings should not
change). Every scenario is on the 8-bit wire: EVERY pass must give the same tokens. In the order of the configurations and then in reverse on the same nodes. Names: code-configuration-run.
  sw8     1 Gbit/s with a switch, 1,436 bytes of payload: today (window 8, no acknowledgements of their own)
  swa     the same, an acknowledgement every 3 delivered datagrams
  sw32    window 32              sw32a   window 32, acknowledgement every 8        sw64a   window 64, every 16
  sw32t   sw32a with 4 dense and 4 expert threads (today 2 and 1)
  vp8     no card, datagrams of 8,192 bytes: today                vp24a   window 24, every 6                 vp8t   today with 4 and 4 threads
Summarised by summarize_prefill.py (and summarize_wire8.py for the nodes' agreement).
Run from the repository root: python .local-lab/nemotron-nano/lan_prefill.py  (writes scenarios.json beside it and prints the sha256; PREFILL_TOKENS=128 writes a short list for a rehearsal)."""
import hashlib
import json
import os
from pathlib import Path

try:
    import prompts
except ModuleNotFoundError:      # no `tokenizers` on this PC: the prompts' ids are then the ones the kit's scenarios.json already holds (the same prompts, the same ids)
    prompts = None

base = Path('.local-lab/nemotron-nano')
PROMPT = int(os.environ.get('PREFILL_TOKENS', '1024'))
GENERATE = 32
private network = dict(datagram=8192, min_datagrams=2, link=dict(mbps=0))
SWITCH = dict(datagram=1436, min_datagrams=2, link=dict(mbps=1000, mtu=1500, switch=True))
FOUR = dict(threads=dict(dense=4, experts=4))
CONFIGS = {
    'sw8': dict(window=8, ack_every=0, **SWITCH), 'swa': dict(window=8, ack_every=3, **SWITCH),
    'sw32': dict(window=32, ack_every=0, **SWITCH), 'sw32a': dict(window=32, ack_every=8, **SWITCH), 'sw64a': dict(window=64, ack_every=16, **SWITCH),
    'sw32t': dict(window=32, ack_every=8, **FOUR, **SWITCH),
    'vp8': dict(window=8, ack_every=0, **private network), 'vp24a': dict(window=24, ack_every=6, **private network), 'vp8t': dict(window=8, ack_every=0, **FOUR, **private network),
}
ORDER = list(CONFIGS) + list(CONFIGS)[::-1]


def prompt_ids():
    if prompts is not None:
        tk = prompts.tokenizer()
        ids = {name: prompts.prompt_ids(tk, name, text, tokens) for name, text, tokens in prompts.PROMPTS if name in ('chatsky', 'code')}
        joined = ids['chatsky'] + ids['code']
    else:
        old = json.loads((base / 'scenarios.json').read_text())
        joined = max((s['prompt'] for s in old), key=len)
    return (joined * (PROMPT // len(joined) + 1))[:PROMPT]


def scenarios():
    ids = prompt_ids()
    out, seen = [], {}
    for cfg in ORDER:
        seen[cfg] = seen.get(cfg, 0) + 1
        out.append(dict(name='code-%s-%d' % (cfg, seen[cfg]), prompt=ids, tokens=GENERATE, int='base', wire='q8', **CONFIGS[cfg]))
    return out


def write():
    data = json.dumps(scenarios(), separators=(',', ':')).encode()
    (base / 'scenarios.json').write_bytes(data)
    return hashlib.sha256(data).hexdigest(), len(data)


if __name__ == '__main__':
    digest, size = write()
    print('scenarios.json', size, 'bytes, sha256', digest)
    for s in json.loads((base / 'scenarios.json').read_text()):
        print(' ', s['name'], len(s['prompt']), 'prompt tokens,', 'datagram', s['datagram'], 'window', s['window'], 'ack', s['ack_every'], 'threads', s.get('threads'), 'link', s['link']['mbps'])
