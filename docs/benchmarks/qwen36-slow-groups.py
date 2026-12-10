"""PERF-309: do the slow machines come in fixed groups within a launch? For every launch, by scenario, the nodes whose experts' time (while writing) is 20 percent above the scenario's median; then for each pair of
nodes how often they are slow together against how often either is. Run from the repository root."""
import glob, itertools, json, statistics

launches = [('PERF-298', 'qwen36-attempt17-window'), ('PERF-302', 'qwen36-attempt18-reading'), ('PERF-303', 'qwen36-attempt19-parts'), ('PERF-305', 'qwen36-attempt20-wire'), ('PERF-306', 'qwen36-attempt21-ab'),
            ('PERF-307', 'qwen36-attempt22-order'), ('PERF-309', 'qwen36')]
for label, folder in launches:
    docs = sorted((json.load(open(f, encoding='utf-8')) for f in glob.glob('.local-lab/%s/campaign/results/ring-qwen-ring-1-*.json' % folder)), key=lambda d: d['node'])
    slow_sets = []
    for k, s in enumerate(docs[0]['scenarios']):
        e = [d['scenarios'][k]['per_pass_ms']['experts'] for d in docs]
        if s['decode_passes'] < 5:
            continue
        m = statistics.median(e)
        slow = frozenset(n for n, v in enumerate(e) if v > 1.2 * m)
        if slow:
            slow_sets.append((s['name'], slow, [round(e[n] / m, 2) for n in sorted(slow)]))
    count = {n: sum(n in x for _, x, _ in slow_sets) for n in range(16)}
    pairs = []
    for a, b in itertools.combinations(range(16), 2):
        both = sum(a in x and b in x for _, x, _ in slow_sets)
        either = sum(a in x or b in x for _, x, _ in slow_sets)
        if both >= 2 and both / either >= 0.75:
            pairs.append(((a, b), both, either))
    print('\n== %s: scenarios with a slow node %d of %d' % (label, len(slow_sets), len(docs[0]['scenarios'])))
    for name, slow, ratio in slow_sets[:12]:
        print('   %-18s slow %s  x%s' % (name, sorted(slow), ratio))
    print('   times each node was slow:', {n: c for n, c in count.items() if c})
    print('   pairs slow together (both, either; 75%% or more):', sorted(pairs, key=lambda p: -p[1]))
