"""PERF-335: the three changes before and after on the ring of 16, from the sixteen nodes' results. Every node the same tokens; the ways of a length the same tokens. Per read: prompt tokens a second, a pass of
node 0 (computing, waiting, the exchange thread in the sums); the first drafted round after it, the head's time, the writing that follows, the rounds' middle times; the sums alone. The nodes' spread of computing.
Usage: python summarize_three.py RESULTS_DIR"""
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
    m = re.match(r'l(\d+)-(s4k)?', s['name'])
    if m:
        ways.setdefault(m[1] + (m[2] or ''), []).append(tuple(s['tokens']))
for n, got in ways.items():
    print('length %-8s: every way the same tokens: %s (%d ways)' % (n, len(set(got)) == 1, len(got)))
print()
print('%-18s %9s %7s | %-30s | %9s %9s | %8s %8s %8s %8s' % ('read', 'read tok/s', 'seconds', 'pass node 0: mix exp wait sums', '1st round', 'head ms', 'write t/s', 'r1 ms', 'r2 ms', 'r3 ms'))
for s in first:
    if not s['name'].startswith('l'):
        continue
    p = s.get('prefill_per_pass_ms') or {}
    d = s.get('decode_ms') or {}
    w = s.get('per_pass_ms') or {}
    r = s.get('by_drafts') or {}
    mid = lambda k: '%.1f' % r[k]['ms_p50'] if k in r else '-'
    print('%-18s %9.1f %7.1f | %6.0f %6.0f %6.0f %6.0f     | %9.0f %9.0f | %8.1f %8s %8s %8s' % (
        s['name'], s.get('prefill_tokens_per_second') or 0, (s.get('prefill_ms') or 0) / 1e3, p.get('mixer', 0), p.get('experts', 0), p.get('exchange', 0), p.get('summing', 0),
        d.get('max', 0), w.get('draft', 0) * s.get('decode_passes', 0), s.get('tokens_per_second') or 0, mid('1'), mid('2'), mid('3')))
print()
for s in first:
    if s['name'].startswith('w-'):
        r = s.get('by_drafts') or {}
        print('%-14s %.1f tokens a second; rounds ms %s' % (s['name'], s['tokens_per_second'], ' '.join('%s:%.1f' % (k, v['ms_p50']) for k, v in sorted(r.items()))))
for s in first:
    if s['name'].startswith('sums-'):
        for e in s.get('sums') or []:
            if 'rows' in e and 'int4_us' in e:
                print('%-12s sum of %5d rows alone: %8.0f us on the 4-bit wire' % (s['name'], e['rows'], e['int4_us']))
print()
for k, s in enumerate(first):
    if s['name'].startswith('l16000'):
        p = sorted(d['scenarios'][k]['per_pass_ms']['mixer'] + d['scenarios'][k]['per_pass_ms']['experts'] for d in docs)
        m = sorted(d['scenarios'][k]['decode_ms']['max'] for d in docs)
        print('%-18s writing: computing a pass over the nodes least %.0f, middle %.0f, most %.0f ms; first round %.0f to %.0f ms' % (s['name'], p[0], p[len(p) // 2], p[-1], m[0], m[-1]))
