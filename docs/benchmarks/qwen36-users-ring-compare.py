"""PERF-314: the several-users run from the sixteen nodes' results: every node the same streams; the first two users of every scenario write what the single-user chat and code write; tokens a second together and
each, by scenario and averaged over the two runs of each way. Usage: python compare_users.py RESULTS_DIR"""
import json, pathlib, sys

docs = sorted((json.loads(p.read_text()) for p in pathlib.Path(sys.argv[1]).glob('ring-qwen-ring-1-*.json')), key=lambda d: d['node'])
first = docs[0]['scenarios']
by = {s['name']: s for s in first}
print('%d nodes' % len(docs))
bad = [s['name'] for k, s in enumerate(first) if any(d['scenarios'][k]['tokens'] != s['tokens'] for d in docs)]
print('nodes disagree:', bad or 'none')
ways = {}
for s in first:
    if s.get('users', 1) < 2:
        if s['name'].startswith('u1'):
            print('%-14s 1 user    %6.1f tok/s (drafts as the application chooses)' % (s['name'], s['tokens_per_second']))
        continue
    same = [s['streams'][k] == by[ref]['tokens'] for k, ref in ((0, 'u1-chat-a'), (1, 'u1-code-a'))]
    p = s['per_pass_ms']
    print('%-14s %d users  together %6.1f tok/s, each %5.1f | pass %5.1f ms mixer %5.1f experts %5.1f exchange %5.1f head %4.1f | cores %.2f | flight %s | users 0,1 as alone %s' % (
        s['name'], s['users'], s['tokens_per_second'], s['tokens_per_second_each'], p['total'], p['mixer'], p['experts'], p['exchange'], p['head'], s.get('decode_cpu_cores') or 0,
        s['round_choice']['flight_for_1_2_3_drafts'], same))
    ways.setdefault((s['users'], s['together_parts']), []).append(s)
print('\nall sixteen nodes (ms a pass): experts and mixer, least / middle / most; nodes whose experts take over 1.2 times the middle')
for k, s in enumerate(first):
    if s.get('users', 1) < 2:
        continue
    experts = [d['scenarios'][k]['per_pass_ms']['experts'] for d in docs]
    mixer = [d['scenarios'][k]['per_pass_ms']['mixer'] for d in docs]
    middle = sorted(experts)[len(experts) // 2]
    slow = [d['node'] for d, e in zip(docs, experts) if e > 1.2 * middle]
    print('%-14s experts %5.1f / %5.1f / %5.1f  mixer %5.1f / %5.1f / %5.1f  slow nodes %s' % (
        s['name'], min(experts), middle, max(experts), min(mixer), sorted(mixer)[len(mixer) // 2], max(mixer), slow or 'none'))

print('\nmean of the two runs of each way:')
for (users, parts), runs in ways.items():
    total = sum(r['tokens_per_second'] for r in runs) / len(runs)
    print('  %d users, %-14s together %6.1f tok/s, each %5.1f  (%s)' % (users, 'a row a part' if parts is None else 'in %d part(s)' % parts, total, total / users, ', '.join('%.1f' % r['tokens_per_second'] for r in runs)))
