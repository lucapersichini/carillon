"""PERF-331: reading and writing on the ring of 16 across lengths, from the sixteen nodes' results. Every node the same tokens in every scenario; the ways of a read of one length the same first 8 tokens;
reads by length and way (prompt tokens a second, a pass of node 0: computing, waiting, the exchange thread in the sums), the writing that follows, several users, the sums alone, the joining text.
Usage: python summarize_lengths.py RESULTS_DIR"""
import json
import pathlib
import re
import sys

docs = sorted((json.loads(p.read_text()) for p in pathlib.Path(sys.argv[1]).glob('ring-qwen-ring-1-*.json')), key=lambda d: d['node'])
first = docs[0]['scenarios']
print('%d nodes, kernel %s, wall %.0f s' % (len(docs), docs[0].get('int_kernel'), docs[0].get('wall_s', 0)))
disagree = [s['name'] for k, s in enumerate(first) if any(d['scenarios'][k]['tokens'] != s['tokens'] for d in docs)]
print('nodes disagree:', disagree or 'none')
ways = {}
for s in first:
    m = re.match(r'l(\d+)-([a-z0-9]+)', s['name'])
    if m:
        ways.setdefault(int(m[1]), {}).setdefault(m[2], []).append(s)
for n, by in ways.items():
    prefixes = {tuple(s['tokens'][:8]) for runs in by.values() for s in runs}
    print('length %5d: every way the same first 8 tokens: %s' % (n, len(prefixes) == 1))
print()
print('%-18s %6s %9s %8s | %-48s | %-9s %7s' % ('read', 'tokens', 'read tok/s', 'seconds', 'a pass of node 0, ms: mixer experts waiting in-sums rows', 'write t/s', 't/round'))


def rounds(s):
    done = s.get('by_drafts') or {}
    r = sum(v['rounds'] for v in done.values())
    return sum(v['tokens'] for v in done.values()) / r if r else 0


for s in first:
    if s.get('prefill_tokens_per_second') is None or 'users' in s or s['name'] == 'sums-alone':
        continue
    p = s.get('prefill_per_pass_ms') or {}
    rows = p.get('rows', 0) / max(p.get('passes', 1), 1)
    write = s.get('tokens_per_second') if s.get('written', 0) >= 32 else None
    print('%-18s %6d %9.1f %8.1f | %7.0f %7.0f %7.0f %8s %5.0f              | %9s %7s' % (
        s['name'], s.get('prompt_tokens', 0), s['prefill_tokens_per_second'], s.get('prefill_ms', 0) / 1e3, p.get('mixer', 0), p.get('experts', 0), p.get('exchange', 0),
        '%.0f' % p['summing'] if 'summing' in p else '-', rows, '%.1f' % write if write else '-', '%.2f' % rounds(s) if write else '-'))
print()
for s in first:
    if 'users' in s and 'join_rows' not in s:
        print('%-14s %d users: %.1f tokens a second together, %.1f each; pass %.1f ms' % (s['name'], s['users'], s['tokens_per_second'], s['tokens_per_second_each'], s['per_pass_ms']['total']))
    if 'join_rows' in s:
        print('%-14s %d rows joined: read at %.1f tok/s; users together before %.1f, while read %.1f, after %.1f; longest wait %.0f ms' % (
            s['name'], s['join_rows'], s['read_tokens_per_second'], s['users_tokens_per_second_before'], s['users_tokens_per_second_during'], s['users_tokens_per_second_after'], s['users_longest_wait_ms']))
for s in first:
    if s['name'] == 'sums-alone':
        print()
        for e in s.get('sums') or []:
            if 'rows' in e and 'int4_us' in e:
                print('sum of %5d rows alone: %.0f us on the 4-bit wire, %.0f on the 8-bit' % (e['rows'], e['int4_us'], e['q8_us']))
spread = []
for k, s in enumerate(first):
    if s['name'].startswith('l16000') or s['name'].startswith('l4000-new'):
        compute = sorted(d['scenarios'][k]['prefill_per_pass_ms']['mixer'] + d['scenarios'][k]['prefill_per_pass_ms']['experts'] for d in docs)
        print('%-18s computing a pass over the nodes: least %.0f, middle %.0f, most %.0f ms' % (s['name'], compute[0], compute[len(compute) // 2], compute[-1]))
