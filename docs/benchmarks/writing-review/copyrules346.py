"""Other rules for copying (PERF-346), REPLAYED on the tokens the real model wrote on the ring of 16 in PERF-346 and in PERF-344, and on made-up texts built to make copies miss: modelled speeds against the head
alone, not measured ones. As in copybackoff.py the copy rule is run again on the tokens (the copied rounds are exact up to where the head's rounds end), a round of the head is not run (as many tokens as the head's
rounds of the task took on the ring, its median time), and a copied round of d drafts costs c3 + (c7 - c3) max(d - 3, 0) / 4 with c3 the head's 3-draft round less its drafting (3.5 ms) and c7 the ring's median of 7
copied drafts. Every rule brakes as the node does (rest 1, 2, 4, 8, 16 after copied rounds of which fewer than half were taken) unless said. `after a miss: N`: after such a round N tokens must agree before copying,
until a copied round pays; `start at 3`: at most 3 copied until a copied round is taken whole. These rules were tried on the texts of PERF-346; those of PERF-344 and the made-up ones were not used to choose.

python copyrules346.py SCENARIOS346.json NODE0_346.json SCENARIOS344.json NODE0_344.json
(the scenarios as qwen36-brake-ring-scenarios.py and qwen36-copy-ring-scenarios.py write them; the results: qwen36-brake-ring-node0.json and qwen36-copy-ring-node0.json)"""
import json
import sys

from copybackoff import cases, copied_from

RULES = {
    'now': {},
    'no brake': dict(brake=False),
    'match 8': dict(matching=8),
    'match 10': dict(matching=10),
    'start at 3': dict(start=3),
    'rest 2 to 32': dict(first=2, longest=32),
    'after a miss: 10': dict(wary=10),
    'after a miss: 12': dict(wary=12),
    'after a miss: 16': dict(wary=16),
    'miss 12, no rest': dict(wary=12, brake=False),
}


def replay(prompt, said, head_tokens, head_ms, c3, c7, rule, copying=True):
    """Tokens a second of writing said[1:] after the prompt and said[0]"""
    p, ms, owed, rest, last, allow, wary = 0, 0.0, 0.0, 0, 0, rule.get('start', 7), False
    end = len(said) - 1
    while p < end:
        most = end - p
        copied = []
        if copying and most >= 2 and rest == 0:
            want = min(allow, most - 1)
            copied = copied_from(prompt + said[:p], said[p], rule['wary'] if wary else rule.get('matching', 6), want)
            if len(copied) < min(want, 3):
                copied = []
        rest = max(rest - 1, 0)
        if not copied:
            owed += head_tokens
            step = max(1, int(owed))
            owed -= step
            ms += head_ms
            p += step
            continue
        right = 0
        while right < len(copied) and p + 1 + right < end and copied[right] == said[p + 1 + right]:
            right += 1
        d = len(copied)
        ms += c3 + (c7 - c3) * max(d - 3, 0) / 4
        p += 1 + right
        missed = 2 * right < d
        if rule.get('brake', True):
            last = min(max(2 * last, rule.get('first', 1)), rule.get('longest', 16)) if missed else 0
            rest = last if missed else rest
        if 'wary' in rule:
            wary = missed
        if 'start' in rule:
            allow = 7 if right == d else (rule['start'] if missed else allow)
    return end * 1e3 / ms


def of_this_launch(scenarios, results):
    for task in ('records', 'table', 'cases', 'rewrite', 'edit', 'long16', 'long32'):
        runs = lambda way: [s for n, s in results.items() if n.startswith(task + '-' + way + '-')]
        head, brake, free = runs('head'), runs('brake'), runs('nobrake')
        average = lambda l: sum(s['tokens_per_second'] for s in l) / len(l)
        threes = [s['by_drafts']['3'] for s in head]
        head_tokens = sum(r['tokens'] for r in threes) / sum(r['rounds'] for r in threes)
        head_ms = sum(r['ms_p50'] for r in threes) / len(threes)
        sevens = [s['by_drafts']['7']['ms_p50'] for s in brake if '7' in s['by_drafts']]
        measured = '%.2f / %s' % (average(brake) / average(head), '%.2f' % (average(free) / average(head)) if free else '-')
        prompt = scenarios[task + '-brake-1']['prompt']
        yield task, measured, prompt, head[0]['tokens'], head_tokens, head_ms, head_ms - 3.5, sum(sevens) / len(sevens) if sevens else 72.0


def table(title, rows):
    print(title)
    print('%-12s %-14s ' % ('case', 'measured') + ' '.join('%17s' % name for name in RULES))
    for case, measured, prompt, said, head_tokens, head_ms, c3, c7 in rows:
        plain = replay(prompt, said, head_tokens, head_ms, c3, c7, {}, False)
        print('%-12s %-14s ' % (case, measured) + ' '.join('%16.2fx' % (replay(prompt, said, head_tokens, head_ms, c3, c7, rule) / plain) for rule in RULES.values()))


def main():
    load = lambda path: json.load(open(path, encoding='utf-8'))
    scenarios, results = {s['name']: s for s in load(sys.argv[1])}, {s['name']: s for s in load(sys.argv[2])['scenarios']}
    table('PERF-346 texts (measured: copies with / without the brake, against the head alone)', of_this_launch(scenarios, results))
    scenarios, results = {s['name']: s for s in load(sys.argv[3])}, {s['name']: s for s in load(sys.argv[4])['scenarios']}
    rows = []
    for case, prompt, said, head_tokens, head_ms, c7, measured in cases(scenarios, results):
        rows.append((case, '%.2f' % (measured[1] / measured[0]) if measured else '-', prompt, said, head_tokens, head_ms, head_ms - 3.5 if measured else 44.5, c7))
    print()
    table('PERF-344 texts (measured: copies without a brake) and texts made to miss', rows)


if __name__ == '__main__':
    main()
