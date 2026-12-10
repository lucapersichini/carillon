"""The scenarios of the HALF-A-ROW experiment on the 16-node ring of Nemotron 3 Nano (2026-11-26): the 8-bit message of a row sent whole against sent in 2 parts, each forwarded to the next butterfly step as soon as it is summed
(`"pieces": 2`, `nemotron-ring-node --pieces`; `mesh_engine::allreduce`), with and without the emulated 1 Gbit/s card. Derived, not measured: about 3 wire times of a part a layer, 36 microseconds, 1.9 ms a token at 1 Gbit/s
(about 45 to 49 tokens a second with a switch) and nothing with no card. The same run reads a 3 ms retransmission timer on the switch's configurations (7 to 8 percent of the datagrams were sent again at 1 Gbit/s, PERF-237).

Every scenario is on the 8-bit wire, so EVERY pass of a prompt must give the same tokens: neither the parts nor the card nor the timer changes a bit. Short passes (chat and code, 128 tokens, no drafts), in the order of the
configurations and then in the reverse order on the same nodes. Names: prompt-configuration-run.
  vpcw / vpcp   no card, datagrams of 8,192 bytes at least 2 a message (a row whole in 1 datagram, in parts in 2)
  g1w / g1p     1 Gbit/s, MTU 1,500, datagrams of 1,436 bytes of payload (a row in 2 datagrams either way)
  sww / swp     the same with a store-and-forward switch: an office's LAN
  swwt / swpt   the switch's, with the links' lowest retransmission timeout at 3 ms (300 microseconds unless set)
(`w` whole, `p` parts.) Summarised by summarize_wire8.py (its "as first" column must be yes everywhere).
Run from the repository root: python .local-lab/nemotron-nano/lan_pieces.py  (writes scenarios.json beside it and prints the sha256)."""
import hashlib
import json
from pathlib import Path

try:
    import prompts
except ModuleNotFoundError:      # no `tokenizers` on this PC: the prompts' ids are then the ones the kit's scenarios.json already holds (the same prompts, the same ids)
    prompts = None

base = Path('.local-lab/nemotron-nano')
GENERATE = 128
private network = dict(datagram=8192, min_datagrams=2, link=dict(mbps=0))
GIGABIT = dict(datagram=1436, min_datagrams=2, link=dict(mbps=1000, mtu=1500, switch=False))
SWITCH = dict(datagram=1436, min_datagrams=2, link=dict(mbps=1000, mtu=1500, switch=True))
CONFIGS = {
    'vpcw': dict(pieces=1, **private network), 'vpcp': dict(pieces=2, **private network),
    'g1w': dict(pieces=1, **GIGABIT), 'g1p': dict(pieces=2, **GIGABIT),
    'sww': dict(pieces=1, **SWITCH), 'swp': dict(pieces=2, **SWITCH),
    'swwt': dict(pieces=1, rto_min_us=3000, **SWITCH), 'swpt': dict(pieces=2, rto_min_us=3000, **SWITCH),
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
        # the code prompt (300 tokens, a long prefill) only in the first run of a configuration: the run's length is the lease's
        for prompt in ('chatsky', 'code') if run == 1 else ('chatsky',):
            out.append(dict(name='%s-%s-%d' % (prompt, cfg, run), prompt=ids[prompt], tokens=GENERATE, int='base', wire='q8', **CONFIGS[cfg]))
    return out


def write():
    data = json.dumps(scenarios(), separators=(',', ':')).encode()
    (base / 'scenarios.json').write_bytes(data)
    return hashlib.sha256(data).hexdigest(), len(data)


if __name__ == '__main__':
    digest, size = write()
    print('scenarios.json', size, 'bytes, sha256', digest)
    for s in json.loads((base / 'scenarios.json').read_text()):
        print(' ', s['name'], s['wire'], len(s['prompt']), 'prompt tokens,', s['tokens'], 'to generate,', 'datagram', s['datagram'], 'link', s['link'], 'pieces', s['pieces'], 'rto', s.get('rto_min_us', 300))
