"""Re-reads the join scenarios of PERF-340 (node 0's JSON): the writers' and the text's rates only while the writers still had tokens to write.
Usage: python -I join_recheck.py NODE0_JSON"""
import json, sys
d = json.load(open(sys.argv[1]))
for s in d['scenarios']:
    if not s['name'].startswith('join'):
        continue
    st = s['per_step_ms']
    joined = st[s['join_after'] - 1][0]
    last = max(i for i, (t, n) in enumerate(st) if n > 0)
    end_writers = st[last][0]
    first = joined + s['join_ms']
    after = st[s['join_after']: last + 1]
    tok = sum(n for _, n in after)
    prev, reading, writing_ms, reads = joined, 0, 0.0, []
    durs = []
    for t, n in after:
        durs.append(t - prev); prev = t
    # a step that also read a piece is the long one (> 200 ms on this ring)
    long_ = [x for x in durs if x > 200]
    short = [x for x in durs if x <= 200]
    base = sorted(short)[len(short) // 2]
    read_ms = sum(x - base for x in long_)
    print('%s: writers alive %.1f s of the %.1f s read (%.0f%%)' % (s['name'], (end_writers - joined) / 1e3, s['join_ms'] / 1e3, 100 * (end_writers - joined) / s['join_ms']))
    print('   while alive: writers %.1f t/s (reported "during": %.1f); %d read steps of %d, about %.0f%% of the time reading; text about %.0f rows/s if pieces of 32 (reported %.0f)' % (
        tok * 1e3 / (end_writers - joined), s['users_tokens_per_second_during'], len(long_), len(after), 100 * read_ms / (end_writers - joined),
        32 * len(long_) * 1e3 / (end_writers - joined), s['read_tokens_per_second']))
