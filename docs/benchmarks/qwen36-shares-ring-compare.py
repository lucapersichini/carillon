"""PERF-319: what holds a node's computing, from the sixteen nodes' results: every node the same streams (silent scenarios keep none); every way of a count of users the same streams as its first (shares may
differ); tokens a second together and each, node 0's pass, and over the sixteen nodes the middle of mixer plus experts. Usage: python compare_hold.py RESULTS_DIR"""
import json, pathlib, sys

docs = sorted((json.loads(p.read_text()) for p in pathlib.Path(sys.argv[1]).glob('ring-qwen-ring-1-*.json')), key=lambda d: d['node'])
first = docs[0]['scenarios']
print('%d nodes' % len(docs))
bad = [s['name'] for k, s in enumerate(first) if any(d['scenarios'][k]['tokens'] != s['tokens'] for d in docs)]
print('nodes disagree:', bad or 'none')
reference, ways, shared = {}, {}, {}
for k, s in enumerate(first):
    parts = s['name'].split('-')
    if len(parts) < 3:
        continue
    users, way = s.get('users', 1), parts[1]
    if s.get('scatter'):
        stream = s.get('streams') or s['tokens']
        shared.setdefault(users, stream)
        if stream != shared[users]:
            print('OTHER TOKENS BY SHARES:', s['name'])
    if not s.get('silent') and not s.get('scatter'):
        stream = s.get('streams') or s['tokens']
        reference.setdefault(users, stream)
        if stream != reference[users]:
            print('OTHER TOKENS:', s['name'])
    compute = sorted(d['scenarios'][k]['per_pass_ms']['mixer'] + d['scenarios'][k]['per_pass_ms']['experts'] for d in docs)
    p = s['per_pass_ms']
    ways.setdefault((users, way), []).append((s['tokens_per_second'], p['total'], p['mixer'], p['experts'], p['exchange'], p['head'], compute[len(compute) // 2], compute[0], compute[-1]))
print('%-3s %-13s %16s %8s %7s %8s %8s %6s   %s' % ('', 'way', 'tok/s (two runs)', 'pass ms', 'mixer', 'experts', 'waiting', 'head', 'mixer+experts over nodes: least / middle / most'))
for (users, way), runs in ways.items():
    mean = [sum(r[i] for r in runs) / len(runs) for i in range(9)]
    print('u%-2d %-13s %7.1f (%s) %8.1f %7.1f %8.1f %8.1f %6.1f   %.1f / %.1f / %.1f' % (users, way, mean[0], ', '.join('%.1f' % r[0] for r in runs), mean[1], mean[2], mean[3], mean[4], mean[5], mean[7], mean[6], mean[8]))
