"""PERF-291 / PERF-292: read node 0's result of the diagnostic ring run (the tables of the index).

python qwen36-flight-ring-analyse.py qwen36-flight-ring-node0.json
"""
import json
import sys

path = sys.argv[1]
d = json.load(open(path, encoding='utf-8'))
S = {s['name']: s for s in d['scenarios']}
print('nodes', d.get('nodes'), 'threads', d.get('threads'), 'wire choice', d.get('wire_choice'))
print()
print('== writing: tokens a second and a pass (round) in ms, by scenario')
for name, s in S.items():
    p = s['per_pass_ms']
    print('%-24s %5.1f tok/s | round p50 %5.1f ms | mixer %5.2f experts %5.2f wait %5.2f head %.2f draft %s rows/pass %.2f | resent %s' % (
        name, s['tokens_per_second'], s['decode_ms']['p50'], p['mixer'], p['experts'], p['exchange'], p['head'], p.get('draft'), p['rows'] / max(p['passes'], 1), s['links_delta']['retransmitted']))

print()
print('== the sums alone (time_sums)')
for name in ('s-gigabit', 's-fast'):
    s = S[name]
    print(name)
    for e in s['sums'] or []:
        if 'rows' in e:
            print('   a sum of %2d row(s): 8-bit wire %.0f us, 4-bit wire %.0f us' % (e['rows'], e['q8_us'], e['int4_us']))
        elif 'profile_rows' in e:
            steps = ', '.join('%s %.1f us/%.1f' % (x['step'], x['us'], x['calls']) for x in e['steps_us'])
            print('   profile of a %d-row sum (a sum %.0f us): %s' % (e['profile_rows'], e['profile_total_us'], steps))
    rows = {}
    for e in s['sums'] or []:
        if 'rows_of_80_sums' in e:
            r = e['rows_of_80_sums']
            rows.setdefault((r['rows'], r['work_us']), []).append(r)
    for (rows_n, work), cells in sorted(rows.items()):
        print('   %d row(s), %d us of computing between:' % (rows_n, work))
        for r in cells:
            parts = {x['step']: (x['us'], x['calls']) for x in r['a_sum_us']}
            print('      %-95s %7.1f ms | turns %5.0f looks %5.1f yields %5.1f | empty poll %5.1f us/%3.0f, send %5.1f us/%.0f, receive %5.1f us/%.0f' % (
                r['way'][:95], r['ms'], r['turns_a_sum'], r['looks_a_sum'], r['yields_a_sum'], parts['empty poll'][0], parts['empty poll'][1], parts['send'][0], parts['send'][1], parts['receive'][0], parts['receive'][1]))

print()
print('== part times (microseconds a call)')
for name, s in S.items():
    if s.get('part_times'):
        print(name)
        for p in sorted(s['part_times'], key=lambda p: (p['part'] is None, p['part'] or 0, p['experts'])):
            print('   part %-5s %-7s calls %6d mean %6.0f p10 %5.0f p50 %5.0f p90 %5.0f' % (p['part'], 'experts' if p['experts'] else 'mixers', p['calls'], p['mean_us'], p['p10_us'], p['p50_us'], p['p90_us']))

print()
print('== the head\'s certainty against whether the model took the draft')
for name in ('c-chat', 'c-code', 'c-prose'):
    s = S[name]
    c = s['head_certainty'] or []
    print(name, len(c), 'drafts judged,', sum(1 for x in c if x[2]), 'taken')
    for place in (0, 1, 2):
        rows = [x for x in c if x[0] == place]
        if not rows:
            continue
        edges = [0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0001]
        line = []
        for lo, hi in zip(edges, edges[1:]):
            b = [x for x in rows if lo <= x[1] < hi]
            if b:
                line.append('%.2f-%.2f: %d/%d' % (lo, min(hi, 1.0), sum(1 for x in b if x[2]), len(b)))
        print('   draft %d: taken %d of %d (%.0f%%); by certainty %s' % (place, sum(1 for x in rows if x[2]), len(rows), 100 * sum(1 for x in rows if x[2]) / len(rows), '; '.join(line)))

print()
print('== the ring\'s own choice at its start and in g-chat-timed')
print(S['warm-up'].get('round_choice'))
print(S['g-chat-timed'].get('round_choice'))
