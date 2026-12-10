"""PERF-309: by scenario, the experts' time on the sixteen nodes (those 20 percent above the scenario's median are "slow"), the speed, and for the slow and the other nodes where the roles ran: the share of the first
worker's pieces on the processor the exchanges were last on, the roles' most used processor, and the processor that took most of the network's interrupts. Usage: python compare_place.py RESULTS_DIR"""
import json, pathlib, statistics, sys

docs = sorted((json.loads(p.read_text()) for p in pathlib.Path(sys.argv[1]).glob('ring-qwen-ring-1-*.json')), key=lambda d: d['node'])
print('%d nodes' % len(docs))
top = lambda v: max(range(len(v)), key=v.__getitem__) if v and max(v) else None


def about(s):
    roles = {r['role']: r for r in s['cores']['roles']}
    worker = roles['worker1']
    share = lambda r: ('%d%%@%s' % (round(100 * max(r['on_cpu']) / r['pieces']), top(r['on_cpu']))) if r['pieces'] else '-'
    chunk = lambda r: r['busy_ms'] / r['pieces'] if r['pieces'] else 0
    return 'caller %s w1 %s exch %s | beside %2.0f%% | chunk ms caller %.3f w1 %.3f, w1 pieces %d of %d | irq cpu %s rx cpu %s' % (
        share(roles['caller']), share(worker), share(roles['exchange']), 100 * worker['beside_exchange'] / max(worker['pieces'], 1), chunk(roles['caller']), chunk(worker), worker['pieces'], worker['pieces'] + roles['caller']['pieces'],
        top(s['machine']['net_irqs']), top(s['machine']['net_rx_softirqs']))


for k, first in enumerate(docs[0]['scenarios']):
    s = [d['scenarios'][k] for d in docs]
    experts = [x['per_pass_ms']['experts'] for x in s]
    middle = statistics.median(experts)
    slow = [n for n, e in enumerate(experts) if e > 1.2 * middle]
    agree = len({json.dumps(x['tokens']) for x in s}) == 1
    key = 'prefill_tokens_per_second' if first['name'].startswith('r-') else 'tokens_per_second'
    print('\n%-18s %6.1f tok/s%s | experts median %.1f, min %.1f max %.1f, slow nodes %s | draft %.2f total %.1f | %s' % (
        first['name'], first['tokens_per_second'], ' (prompt %.1f)' % first['prefill_tokens_per_second'] if key.startswith('prefill') else '', middle, min(experts), max(experts), slow or 'none',
        first['per_pass_ms']['draft'], first['per_pass_ms']['total'], 'agree' if agree else 'NODES DISAGREE'))
    for n in slow[:4]:
        print('   slow node %2d (%.1f): %s' % (n, experts[n], about(s[n])))
    fastest = sorted(range(len(s)), key=experts.__getitem__)[:2]
    for n in fastest:
        print('   fast node %2d (%.1f): %s' % (n, experts[n], about(s[n])))
