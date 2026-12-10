"""PERF-340: users writing together on the ring of 16 with and without drafts, from the sixteen nodes' results. Every node the same streams; every way of a count of users the same streams. Per scenario: tokens a
second each and together, tokens a pass, drafts verified and taken, a pass of node 0 (computing, the draft heads, waiting, the exchange thread in the sums); the one user's chat; the join. Usage:
python summarize_users_drafts.py RESULTS_DIR"""
import json
import pathlib
import re
import sys

docs = sorted((json.loads(p.read_text()) for p in pathlib.Path(sys.argv[1]).glob('ring-qwen-ring-1-*.json')), key=lambda d: d['node'])
first = docs[0]['scenarios']
print('%d nodes, kernel %s, wall %.0f s' % (len(docs), docs[0].get('int_kernel'), docs[0].get('wall_s', 0)))
key = lambda s: json.dumps(s.get('streams', s.get('tokens')))
disagree = [s['name'] for k, s in enumerate(first) if any(key(d['scenarios'][k]) != key(s) for d in docs)]
print('nodes disagree:', disagree or 'none')
groups = {}
for s in first:
    m = re.match(r'(u\d|join)-([a-z0-9]+)', s['name'])
    if m and m[1] != 'u1':
        groups.setdefault(m[1], {})[s['name']] = key(s)
for n, by in groups.items():
    print('%-5s every way the same tokens: %s (%d ways)' % (n, len(set(by.values())) == 1, len(by)))
print()
print('%-12s %9s %9s %7s %9s %7s | %s' % ('scenario', 't/s each', 'together', 'a pass', 'verified', 'taken', 'a pass of node 0, ms: mixer experts draft exchange(waiting) summing total'))
for s in first:
    if re.match(r'u[23]-', s['name']):
        p = s.get('per_pass_ms') or {}
        print('%-12s %9.1f %9.1f %7.2f %9s %7s | %5.1f %5.1f %5.1f %5.1f %5.1f %6.1f' % (
            s['name'], s['tokens_per_second_each'], s['tokens_per_second'], s.get('tokens_a_pass') or 0, s.get('drafts_verified'), s.get('drafts_taken'),
            p.get('mixer', 0), p.get('experts', 0), p.get('draft', 0), p.get('exchange', 0), p.get('summing', 0), p.get('total', 0)))
for s in first:
    if s['name'].startswith('u1-') or s['name'] == 'warm-up':
        r = s.get('by_drafts') or {}
        print('%-12s %.1f tokens a second; rounds ms %s' % (s['name'], s['tokens_per_second'], ' '.join('%s:%.1f' % (k, v['ms_p50']) for k, v in sorted(r.items()))))
for s in first:
    if s['name'].startswith('join-'):
        print('%-12s writers t/s before %.1f during %.1f after %.1f; text %.1f tok/s (%.1f s); longest writers wait %.0f ms' % (
            s['name'], s['users_tokens_per_second_before'], s['users_tokens_per_second_during'], s['users_tokens_per_second_after'], s['read_tokens_per_second'], s['join_ms'] / 1e3, s['users_longest_wait_ms']))
