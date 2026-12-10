"""PERF-342 on the ring of 16: users writing together with and without drafts, the draft heads together or in turn. Every node the same streams; every way of the same prompts the same streams. Per scenario: tokens
a second each and together, tokens a pass, drafts verified and taken, a pass of node 0 (computing, the draft heads, waiting, the exchange thread in the sums); the one user's chat; the text joining, with whether
both writers were still writing when it was read (else its rates are not the writers' while reading, as in PERF-340). Usage: python summarize_review342.py RESULTS_DIR"""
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
    m = re.match(r'(u[23](?:-split|-hard)?|join)-', s['name'])
    if m:
        groups.setdefault(m[1], {})[s['name']] = key(s)
# the split attention's scenarios write the same prompts as the other ones of two users
for n, by in groups.items():
    print('%-9s every way the same tokens: %s (%d ways)' % (n, len(set(by.values())) == 1, len(by)))
if 'u2' in groups and 'u2-split' in groups:
    print('u2 split and unsplit the same tokens:', set(groups['u2'].values()) == set(groups['u2-split'].values()))
print()
print('%-17s %9s %9s %7s %9s %7s | %s' % ('scenario', 't/s each', 'together', 'a pass', 'verified', 'taken', 'a pass of node 0, ms: mixer experts draft exchange(waiting) summing total'))
for s in first:
    if re.match(r'u[23]-', s['name']):
        p = s.get('per_pass_ms') or {}
        print('%-17s %9.1f %9.1f %7.2f %9s %7s | %5.1f %5.1f %5.1f %5.1f %5.1f %6.1f' % (
            s['name'], s['tokens_per_second_each'], s['tokens_per_second'], s.get('tokens_a_pass') or 0, s.get('drafts_verified'), s.get('drafts_taken'),
            p.get('mixer', 0), p.get('experts', 0), p.get('draft', 0), p.get('exchange', 0), p.get('summing', 0), p.get('total', 0)))
print()
means = {}
for s in first:
    m = re.match(r'(u[23]-[a-z0-9]+)-[ab]$', s['name'])
    if m:
        means.setdefault(m[1], []).append(s['tokens_per_second_each'])
for k, v in means.items():
    against = sum(means[k[:2] + '-base']) / len(means[k[:2] + '-base'])
    print('%-9s tokens a second each, mean of %d: %.1f (%+.0f%% on a token each)' % (k, len(v), sum(v) / len(v), 100 * (sum(v) / len(v) / against - 1)))
print()
for s in first:
    if s['name'].startswith('u1-') or s['name'] == 'warm-up':
        r = s.get('by_drafts') or {}
        print('%-12s %.1f tokens a second; rounds ms %s; flight chosen %s' % (s['name'], s['tokens_per_second'], ' '.join('%s:%.1f' % (k, v['ms_p50']) for k, v in sorted(r.items())),
                                                                             (s.get('round_choice') or {}).get('flight_for_1_2_3_drafts')))
for s in first:
    if s['name'].startswith('join-'):
        steps, at = s['per_step_ms'], s['join_after']
        joined = steps[at - 1][0]
        read_end = joined + s['join_ms']
        ends = max(t for t, n in steps if n > 0)
        lengths = [len(x) for x in s['streams'][:s['users']]]
        print('%-12s writers t/s before %.1f during %.1f after %.1f; text %.1f tok/s (%.1f s); longest writers wait %.0f ms; writers ended %.1f s after the text was read (streams %s)' % (
            s['name'], s['users_tokens_per_second_before'], s['users_tokens_per_second_during'], s['users_tokens_per_second_after'], s['read_tokens_per_second'], s['join_ms'] / 1e3, s['users_longest_wait_ms'],
            (ends - read_end) / 1e3, lengths))
        # what the writers wrote in the steps of the text's reading, one writer ended or not
        wrote = [n for t, n in steps if joined < t <= read_end]
        print('             steps while reading %d, of which with fewer than two tokens (a writer ended?) %d' % (len(wrote), sum(1 for n in wrote if n == 1)))
