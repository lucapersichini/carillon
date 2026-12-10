"""PERF-343 on the ring of 16: one writer, drafts copied from the text already read against the draft head alone. Checks that every node wrote the same tokens and every way of a task the same tokens; per
scenario: tokens written, tokens a second, the prompt's read, the copied rounds with their drafts and how many were the text, the rounds by the drafts they read (rounds, tokens, median ms); per task: tokens a
second by way, the mean of its runs, against the head alone. Usage: python qwen36-copy-ring-compare.py RESULTS_DIR"""
import json
import pathlib
import re
import sys

docs = sorted((json.loads(p.read_text()) for p in pathlib.Path(sys.argv[1]).glob('ring-qwen-ring-1-*.json')), key=lambda d: d['node'])
first = docs[0]['scenarios']
print('%d nodes, kernel %s, wall %.0f s' % (len(docs), docs[0].get('int_kernel'), docs[0].get('wall_s', 0)))
disagree = [s['name'] for k, s in enumerate(first) if any(d['scenarios'][k]['tokens'] != s['tokens'] for d in docs)]
print('nodes disagree:', disagree or 'none')
tasks = {}
for k, s in enumerate(first):
    m = re.match(r'^(.*)-(head|c3|c7|c15)-(\d+)$', s['name'])
    if m:
        tasks.setdefault(m[1], []).append((m[2], s, sum(d['scenarios'][k]['links_delta']['retransmitted'] for d in docs)))
    elif s['name'].startswith('chat'):
        tasks.setdefault('chat', []).append(('head', s, sum(d['scenarios'][k]['links_delta']['retransmitted'] for d in docs)))
for task, runs in tasks.items():
    same = len({json.dumps(s['tokens']) for _, s, _ in runs}) == 1
    print('\n== %s: prompt %d tokens, every way the same tokens: %s (%d runs)' % (task, runs[0][1]['prompt_tokens'], same, len(runs)))
    print('%-6s %6s %7s %9s %9s | %-26s | %s' % ('way', 'tokens', 'stopped', 'tok/s', 'read t/s', 'copied: rounds drafts taken', 'rounds by drafts read: drafts:rounds/tokens/median ms'))
    by = {}
    for way, s, resent in runs:
        c = s.get('copied') or {}
        r = s.get('by_drafts') or {}
        copied = '%5s %6s %5s (%s)' % (c.get('rounds', 0), c.get('drafts', 0), c.get('taken', 0), '%.0f%%' % (100 * c['taken'] / c['drafts']) if c.get('drafts') else '-')
        rounds = ' '.join('%s:%d/%d/%.1f' % (n, v['rounds'], v['tokens'], v['ms_p50']) for n, v in sorted(r.items(), key=lambda kv: int(kv[0])))
        print('%-6s %6d %7s %9.1f %9.0f | %-26s | %s%s' % (way, len(s['tokens']) - 1, s.get('stopped'), s['tokens_per_second'], s['prefill_tokens_per_second'], copied, rounds, '  resent %d' % resent if resent else ''))
        by.setdefault(way, []).append(s['tokens_per_second'])
    if 'head' in by:
        head = sum(by['head']) / len(by['head'])
        print('  mean tok/s: ' + ', '.join('%s %.1f (%s)' % (w, sum(v) / len(v), '%+.0f%%' % (100 * (sum(v) / len(v) / head - 1)) if w != 'head' else 'the reference') for w, v in by.items()))
print('\nround choice at the first scenario:', json.dumps((next(s for s in first if s['name'] == 'chat-first').get('round_choice') or {}).get('flight_for_1_2_3_drafts')))
