"""PERF-306: the A/B run's node 0 result, the one-loop rounding ("new") against the way before it ("old"), by family of scenarios. Usage: python compare_ab.py RESULT.json"""
import json, sys

result = json.load(open(sys.argv[1], encoding='utf-8'))['scenarios']
families = {}
for s in result:
    name = s['name']
    way = 'new' if s['one_pass_rounding'] else 'old'
    family = name.split('-new')[0].split('-old')[0]
    families.setdefault(family, {}).setdefault(way, []).append(s)


def line(s):
    p, pre = s['per_pass_ms'], s['prefill_per_pass_ms']
    rounds = {k: round(v['ms_p50'], 1) for k, v in (s.get('by_drafts') or {}).items()}
    return '%-16s %6.1f tok/s | prompt %6.1f tok/s | pass %5.1f draft %5.2f exch %5.1f | rounds %s | flight %s parts %s cost %.2f | cores %.2f | prompt exch %.0f' % (
        s['name'], s['tokens_per_second'], s['prefill_tokens_per_second'], p['total'], p['draft'], p['exchange'], rounds, s['round_choice']['flight_for_1_2_3_drafts'], s['round_choice']['parts_for_1_2_3_drafts'],
        s['round_choice']['draft_cost'], s['decode_cpu_cores'], pre['exchange'])


mean = lambda values: sum(values) / len(values)
for family, ways in families.items():
    for way in ('new', 'old'):
        for s in ways.get(way, []):
            print(line(s))
    if 'new' in ways and 'old' in ways:
        key = 'prefill_tokens_per_second' if family.startswith('r-') else 'tokens_per_second'
        n, o = [s[key] for s in ways['new']], [s[key] for s in ways['old']]
        same = len({json.dumps(s['tokens']) for w in ways.values() for s in w}) == 1
        print('== %-10s new %.1f (%s) old %.1f (%s): new/old %+.1f%%; %s' % (family, mean(n), ', '.join('%.1f' % v for v in n), mean(o), ', '.join('%.1f' % v for v in o), (mean(n) / mean(o) - 1) * 100, 'same tokens' if same else 'TOKENS DIFFER'))
    if family == 's-sums':
        for way in ('new', 'old'):
            for s in ways.get(way, []):
                print(way, 'sums int4 us by rows', {x['rows']: round(x['int4_us']) for x in s['sums'] if 'rows' in x})
