"""PERF-307: the same drafted chat at four moments of one run, from node 0's result (and, with a directory, the spread of the head's time over the sixteen nodes). Usage: python compare_order.py RESULTS_DIR"""
import json, pathlib, sys

docs = sorted((json.loads(p.read_text()) for p in pathlib.Path(sys.argv[1]).glob('ring-qwen-ring-1-*.json')), key=lambda d: d['node'])
first = docs[0]['scenarios']
print('%d nodes' % len(docs))
for k, s in enumerate(first):
    p, m = s['per_pass_ms'], s['machine']
    w = m['writing']
    timed = (s['round_choice'] or {}).get('timed') or {}
    agree = len({json.dumps(d['scenarios'][k]['tokens']) for d in docs}) == 1
    others = [d['scenarios'][k]['machine']['writing'] for d in docs]
    other_cores = [(x['machine_busy_s'] - x['process_cpu_s']) / max(x['wall_s'], 1e-9) for x in others]
    heads = [d['scenarios'][k]['per_pass_ms']['draft'] for d in docs]
    print('%-15s t=%5.0f s up=%5.0f s | %5.1f tok/s | head %5.2f (nodes %.1f-%.1f) mixer %4.1f exp %4.1f exch %4.1f | alone %4.1f | faults/s %6.0f major %d | other cores %.2f (max %.2f) steal %.2f s | huge %6d KiB collapsed %d stalls %d load %.1f | %s' % (
        s['name'], m['since_start_s'], m['uptime_s'], s['tokens_per_second'], p['draft'], min(heads), max(heads), p['mixer'], p['experts'], p['exchange'], timed.get('plain_ms', 0),
        w['minor_faults'] / max(w['wall_s'], 1e-9), w['major_faults'], sum(other_cores) / len(other_cores), max(other_cores), sum(x['steal_s'] for x in others), m['anon_huge_kib'], w['thp_collapse_alloc'], w['compact_stall'], m['load_1m'], 'agree' if agree else 'NODES DISAGREE'))
print('thp setting:', first[0]['machine']['thp'])
