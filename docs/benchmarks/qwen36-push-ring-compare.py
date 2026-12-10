"""PERF-317: the several-users run of the changes of PERF-315 and PERF-316, from the sixteen nodes' results: every node the same streams; without sums by shares, every user's stream the same in every way of its
count of users (users 0 and 1 also the single user's chat and code); with shares, how many users write the same stream as without; tokens a second together and each, node 0's pass, and the experts' time across
the sixteen nodes. Usage: python compare_push.py RESULTS_DIR"""
import json, pathlib, sys

docs = sorted((json.loads(p.read_text()) for p in pathlib.Path(sys.argv[1]).glob('ring-qwen-ring-1-*.json')), key=lambda d: d['node'])
first = docs[0]['scenarios']
by = {s['name']: s for s in first}
print('%d nodes' % len(docs))
bad = [s['name'] for k, s in enumerate(first) if any(d['scenarios'][k]['tokens'] != s['tokens'] for d in docs)]
print('nodes disagree:', bad or 'none')
singles = [s for s in first if s['name'].startswith('u1-')]
chat = [s['tokens'] for s in singles if 'code' not in s['name']]
print('one user, chat: all ways the same tokens: %s' % all(t == chat[0] for t in chat))
for s in singles:
    p = s['per_pass_ms']
    print('%-10s 1 user  %6.1f tok/s | pass %5.1f ms mixer %5.1f experts %5.1f exchange %5.1f' % (s['name'], s['tokens_per_second'], p['total'], p['mixer'], p['experts'], p['exchange']))
ways = {}
reference = {}
for s in first:
    users = s.get('users', 1)
    if users < 2:
        continue
    way = s['name'].split('-')[1]
    if not s.get('scatter'):
        reference.setdefault(users, s['streams'])
        same = [a == b for a, b in zip(s['streams'], reference[users])]
        check = 'every user as in the first way: %s' % all(same)
    else:
        same = [a == b for a, b in zip(s['streams'], reference[users])]
        check = '%d of %d users the same stream as without shares' % (sum(same), users)
    k = [i for i, o in enumerate(first) if o['name'] == s['name']][0]
    experts = sorted(d['scenarios'][k]['per_pass_ms']['experts'] for d in docs)
    p = s['per_pass_ms']
    print('%-10s %2d users together %6.1f each %5.1f | pass %6.1f ms mixer %5.1f experts %5.1f waiting %5.1f head %4.1f kept %4.1f | experts over nodes %.1f/%.1f/%.1f | %s' % (
        s['name'], users, s['tokens_per_second'], s['tokens_per_second_each'], p['total'], p['mixer'], p['experts'], p['exchange'], p['head'], p.get('kept', 0), experts[0], experts[len(experts) // 2], experts[-1], check))
    ways.setdefault((users, way), []).append(s)
alone = {name: by['u1-%s-a' % name] for name in ('new', 'code')}
for users, streams in reference.items():
    print('%d users: user 0 as the chat alone %s, user 1 as the code alone %s' % (users, streams[0][:len(streams[0])] == alone['new']['tokens'][:len(streams[0])], streams[1] == alone['code']['tokens'][:len(streams[1])]))
print('\nmean of the two runs of each way:')
for (users, way), runs in ways.items():
    total = sum(r['tokens_per_second'] for r in runs) / len(runs)
    p = {k: sum(r['per_pass_ms'][k] for r in runs) / len(runs) for k in ('total', 'mixer', 'experts', 'exchange')}
    print('  %2d users %-5s together %6.1f tok/s, each %5.1f  (%s) | pass %6.1f mixer %5.1f experts %5.1f waiting %5.1f' % (users, way, total, total / users, ', '.join('%.1f' % r['tokens_per_second'] for r in runs), p['total'], p['mixer'], p['experts'], p['exchange']))
by_way = {}
for s in singles:
    parts = s['name'].split('-')
    if parts[1] != 'code':
        by_way.setdefault(parts[1], []).append(s['tokens_per_second'])
for way, speeds in by_way.items():
    print('   1 user  %-5s %6.1f tok/s (%s)' % (way, sum(speeds) / len(speeds), ', '.join('%.1f' % v for v in speeds)))
