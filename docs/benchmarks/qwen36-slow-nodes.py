"""PERF-308: what looking at node 0 alone missed. The experts' and the exchange's time a pass on each of the sixteen nodes, for the same drafted chat of five ring launches, and the scenario of a faster launch where half
of the nodes were slow. Run from the repository root; reads the archived results; prints the table."""
import glob, json

runs = [('PERF-298, 08:52 UTC (slow), a-chat-auto', 'qwen36-attempt17-window', 'a-chat-auto'),
        ('PERF-302, 12:45 UTC (slow), a-chat-auto', 'qwen36-attempt18-reading', 'a-chat-auto'),
        ('PERF-305, 16:39 UTC (fast), a-chat-auto', 'qwen36-attempt20-wire', 'a-chat-auto'),
        ('PERF-306, 17:37 UTC (fast), a-chat-old-1', 'qwen36-attempt21-ab', 'a-chat-old-1'),
        ('PERF-307, 18:32 UTC (fast), a-chat-early-1', 'qwen36', 'a-chat-early-1'),
        ('PERF-305, r-parts4-a: reading the source file in 4 parts, the 7 tokens written after it, no drafts', 'qwen36-attempt20-wire', 'r-parts4-a'),
        ('PERF-305, r-parts2-b: the next such scenario of the same run', 'qwen36-attempt20-wire', 'r-parts2-b')]
print('Node 0 to 15, milliseconds a pass while writing. A node is that share of the model in every launch (the same work for the same tokens), on a new machine each launch.')
for title, folder, name in runs:
    docs = sorted((json.load(open(f, encoding='utf-8')) for f in glob.glob('.local-lab/%s/campaign/results/ring-qwen-ring-1-*.json' % folder)), key=lambda d: d['node'])
    s = [next(x for x in d['scenarios'] if x['name'] == name) for d in docs]
    print('\n' + title)
    for key in ('experts', 'exchange', 'mixer', 'draft', 'total'):
        v = [x['per_pass_ms'][key] for x in s]
        print('  %-9s %s' % (key, ' '.join('%5.1f' % q for q in v)))
    both = [x['per_pass_ms']['experts'] + x['per_pass_ms']['exchange'] for x in s]
    print('  experts+exchange: %.1f to %.1f; tokens a second %.1f' % (min(both), max(both), s[0]['tokens_per_second']))
