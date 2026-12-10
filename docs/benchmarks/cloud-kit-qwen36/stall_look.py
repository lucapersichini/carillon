"""Where a ring run lost datagrams (PERF-259): for every scenario the time, the long waits and what the nodes' systems counted, summed over the nodes; the scenarios with long waits node by node.

python stall_look.py RESULTS_DIR     the directory holds the nodes' results (*.json of `qwen-ring-node --out`)

Reading it: `socket.drops` / `udp.RcvbufErrors`: a receive buffer was full (the program did not keep up); `IFACE.*_allowance_exceeded`: cloud queued OR dropped packets at the instance's limits (pps, bandwidth,
connections); `softnet.dropped`, `IFACE.rx_dropped`: the kernel or the card's driver dropped; datagrams missing (ahead, sent again) with every counter at 0: lost outside the nodes. A counter that is not listed was not
available, which is not 0. The counters are summed over the nodes as if each were its own machine (`udp.*` and the interfaces are a machine's: nodes sharing one PC read the same)."""
import json
import sys
from pathlib import Path

docs = [json.loads(p.read_text()) for p in sorted(Path(sys.argv[1]).glob('*.json'))]
docs = sorted((d for d in docs if isinstance(d, dict) and 'scenarios' in d and 'node' in d), key=lambda d: d['node'])
assert docs, 'no node results there'
quiet = ('udp.InDatagrams', 'udp.OutDatagrams', 'softnet.time_squeeze')
counted_names = sorted({n for d in docs for s in d['scenarios'] for n in s.get('system_counted', {})})
print('%d nodes; counted by the systems: %s' % (len(docs), ', '.join(counted_names) or 'nothing'))
stalled = []
for k, first in enumerate(docs[0]['scenarios']):
    all_of = [d['scenarios'][k] for d in docs]
    waits = sum(s['prompt_slow_waits']['count'] + s['decode_slow_waits']['count'] for s in all_of)
    links = {key: sum(s['links_delta'][key] for s in all_of) for key in ('retransmitted', 'duplicates', 'ahead')}
    counted = {n: sum(s['system_counted'].get(n, 0) for s in all_of) for n in counted_names if n not in quiet}
    # the prompt: the slowest node's time; node 0's computing and exchanging (of a pass read in parts, only the waiting)
    pre = first['prefill_per_pass_ms']
    print('%-16s prompt %8.0f ms (computing %6.0f, exchange %6.0f), %6.2f ms a token, long waits %4d, sent again %6d, twice %6d, ahead %6d | %s' % (
        first['name'], max(s['prefill_ms'] for s in all_of), (pre['mixer'] + pre['experts']) * pre['passes'], pre['exchange'] * pre['passes'], first['per_pass_ms']['total'], waits, links['retransmitted'], links['duplicates'], links['ahead'],
        ', '.join('%s %d' % (n, v) for n, v in counted.items() if v) or 'every loss counter 0'))
    if waits:
        stalled.append(k)
for k in stalled:
    print('\n== %s, node by node' % docs[0]['scenarios'][k]['name'])
    for d in docs:
        s = d['scenarios'][k]
        waits = s['prompt_slow_waits']['count'] + s['decode_slow_waits']['count']
        print('node %2d: %3d long waits, sent again %5d, twice %5d, ahead %5d | %s' % (
            d['node'], waits, s['links_delta']['retransmitted'], s['links_delta']['duplicates'], s['links_delta']['ahead'],
            ', '.join('%s %d' % (n, v) for n, v in s['system_counted'].items() if v and n not in quiet) or 'every loss counter 0'))
