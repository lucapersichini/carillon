"""PERF-319: what holds a node's computing on the ring of 16 at an emulated 1 Gbit/s (4-bit wire), each way twice with the order mirrored, in one launch.
8 users writing at once (a row a part): as now ("base"); the mixers' 6-bit codes read packed; sums answered with zeros (each node computes alone: with and without packed codes); 1 and 3 computing threads
(2 unless said); the pool's threads sleeping at once; the thread of the sums giving the processor away after 20 us; no busy polling of the sockets; the links acknowledging every 64 messages (16).
One user with drafts (chat): base, packed, the two threads of a pass in parts waiting turning. 4 users: base, packed. 16 users (96 tokens): rows in two parts, the same with sums by shares, a row a part packed.
Reads scenarios-first.json; writes scenarios.json. Run from the repository root."""
import json
from pathlib import Path

base = Path('.local-lab/qwen36')
first = {s['name']: s for s in json.loads((base / 'scenarios-first.json').read_text(encoding='utf-8'))}
gigabit = {k: first['gigabit'][k] for k in ('link', 'datagram', 'min_datagrams')}
chat, code, prose, long4 = (first[n]['prompt'] for n in ('default-chatcode', 'default-code', 'default-prose', 'default-long'))
prompts = [chat, code, prose] + [long4[at:at + 200] for at in range(0, 2600, 200)]
int4 = dict(wire='int4', **gigabit)


def alone(way, extra, run):
    return dict(name='u1-%s-%s' % (way, run), prompt=chat, tokens=128, stop=[], time_rounds=True, **int4, **extra)


def together(users, way, extra, run):
    return dict(name='u%d-%s-%s' % (users, way, run), prompt=prompts[0], others=prompts[1:users], tokens=96 if users == 16 else 128, stop=[], time_rounds=True, **int4, **extra)


singles = [('base', {}), ('packed', dict(packed=True)), ('hot', dict(hot_handoff=True))]
eight = [('base', {}), ('packed', dict(packed=True)), ('silent', dict(silent=True)), ('silentpacked', dict(silent=True, packed=True)), ('threads1', dict(threads=1)), ('threads3', dict(threads=3)),
         ('pool0', dict(pool_spin_us=0)), ('ovl20', dict(overlap_spin_us=20)), ('busy0', dict(busy_poll=0)), ('ack64', dict(ack_every=64))]
four = [('base', {}), ('packed', dict(packed=True))]
sixteen = [('p2', dict(together_parts=2)), ('p2s', dict(together_parts=2, scatter=True)), ('packed', dict(packed=True))]
scenarios = [dict(name='warm-up', prompt=chat, tokens=32)]
scenarios += [alone(w, e, 'a') for w, e in singles]
for users, ways in ((8, eight), (4, four), (16, sixteen)):
    scenarios += [together(users, w, e, 'a') for w, e in ways]
    scenarios += [together(users, w, e, 'b') for w, e in reversed(ways)]
scenarios += [alone(w, e, 'b') for w, e in reversed(singles)]
assert len(scenarios) <= 40 and len({s['name'] for s in scenarios}) == len(scenarios), len(scenarios)
(base / 'scenarios.json').write_text(json.dumps(scenarios), encoding='utf-8')
print(len(scenarios), [s['name'] for s in scenarios])
