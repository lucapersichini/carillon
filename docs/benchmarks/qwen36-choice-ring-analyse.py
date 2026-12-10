"""PERF-293: read node 0's result of the confirmation ring run (the tables of the index).

python qwen36-choice-ring-analyse.py qwen36-choice-ring-node0.json
"""
import json
import sys

d = json.load(open(sys.argv[1], encoding='utf-8'))
S = {s['name']: s for s in d['scenarios']}
print('nodes', d.get('nodes'), 'threads', d.get('threads'))
print()
print('== writing: tokens a second, round p50 ms, by scenario; the rounds by drafts verified; the choice the ring made')
for name, s in S.items():
    p = s['per_pass_ms']
    rc = s['round_choice']
    by = {k: v['rounds'] for k, v in (s.get('by_drafts') or {}).items()}
    drafts = sum(int(k) * v for k, v in by.items())
    rounds = sum(by.values())
    print('%-22s %5.1f tok/s | round p50 %5.1f ms | mixer %5.2f experts %5.2f wait %5.2f draft %5.2f | rounds %3d drafts verified %3d | flight %s parts %s cost %.2f' % (
        name, s['tokens_per_second'], s['decode_ms']['p50'], p['mixer'], p['experts'], p['exchange'], p.get('draft') or 0, rounds, drafts, rc['flight_for_1_2_3_drafts'], rc['parts_for_1_2_3_drafts'], rc['draft_cost']))
print()
print('== the timing at the ring\'s own start and in the scenarios that time again')
for name, s in S.items():
    t = (s.get('round_choice') or {}).get('timed')
    if t:
        print('%-22s plain %.1f ms; rounds %s; parts %s; flight %s; draft costs %.2f; %.1f s' % (name, t['plain_ms'], [round(x, 1) for x in t['round_ms']], t['parts'], t['flight'], t['draft_cost'], t['seconds']))
print()
print('== part times (microseconds a call, p50)')
for name, s in S.items():
    if s.get('part_times'):
        print(name)
        for p in sorted(s['part_times'], key=lambda p: (p['part'] is None, p['part'] or 0, p['experts'])):
            print('   part %-5s %-7s calls %6d mean %6.0f p10 %5.0f p50 %5.0f p90 %5.0f' % (p['part'], 'experts' if p['experts'] else 'mixers', p['calls'], p['mean_us'], p['p10_us'], p['p50_us'], p['p90_us']))
print()
print('== certainty of the drafts judged in the scenarios that kept it')
for name, s in S.items():
    c = s.get('head_certainty')
    if c:
        print(name, len(c), 'drafts judged,', sum(1 for x in c if x[2]), 'taken')
