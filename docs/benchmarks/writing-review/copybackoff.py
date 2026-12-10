"""What a brake on copying that keeps missing does (PERF-345): a REPLAY of the copy rule (`copied_from` in the ring node, 6 matching, at most 7 copied) on the tokens the real model wrote on the ring of 16
(PERF-344) and on made-up texts built to make copies miss, without a brake and with five. A copied round's drafts and how many were the text follow from the tokens alone; a round of the head is NOT run: it takes
as many tokens as the head's rounds of the same task took on the ring (made-up texts: 3.6 tokens, as new code), and a round costs the ring's measured median (made-up texts: 45 ms with the head, 73 ms with 7 copied).
So the speeds are modelled, not measured; the copied rounds are exact up to where the head's rounds end. A brake that rests stops copying for 1 round after a copied round that misses, then 2, 4, 8, ... while it
goes on missing, up to its longest rest; a copied round that does not miss ends it. `half` is the one in the node (`CopyBrake`). `short`: after a round of which fewer than half were taken, at most 3 are copied
until a copied round is taken whole; `short, rest`: and a miss while short rests too.

python copybackoff.py SCENARIOS.json NODE0.json
(SCENARIOS.json: the scenarios of the run of PERF-344, as docs/benchmarks/qwen36-copy-ring-scenarios.py writes them; NODE0.json: docs/benchmarks/qwen36-copy-ring-node0.json)"""
import json
import random
import sys

MATCHING, MOST, LOOK_BACK = 6, 7, 64
SHORT = 3
HALF = lambda right, d: 2 * right < d
# a brake: whether a copied round of `d` drafts of which `right` were the text misses, the longest rest (0: none), and whether a miss shortens the copies
BRAKES = {
    'no brake': None,
    'under 2': (lambda right, d: right < min(2, d), 16, False),
    'half, to 8': (HALF, 8, False),
    'short': (HALF, 0, True),
    'short, rest': (HALF, 16, True),
    'half': (HALF, 16, False),
}


def copied_from(history, last, matching, want):
    """The tokens that followed the longest, latest place where the sequence ended as it ends now (as `copied_from` in the node, without stop tokens)"""
    n = len(history)
    at = lambda i: history[i] if i < n else last
    best, found = matching - 1, None
    for end in range(n, 0, -1):
        if history[end - 1] != last or end <= best or at(end - 1 - best) != at(n - best):
            continue
        agreed = 1
        while agreed < LOOK_BACK and agreed < end and at(end - 1 - agreed) == at(n - agreed):
            agreed += 1
        if agreed > best:
            best, found = agreed, end
            if agreed >= LOOK_BACK:
                break
    return [] if found is None else history[found:found + want]


def replay(prompt, said, head_tokens, head_ms, copy_ms, copying, brake):
    """said[0] follows the prompt; every round reads said[p] and gives said[p + 1] and the drafts that were the text. Returns tokens a second, copied rounds, copied drafts, taken"""
    p, ms, owed, copies, drafted, taken, last_rest, rest, short = 0, 0.0, 0.0, 0, 0, 0, 0, 0, False
    end = len(said) - 1
    while p < end:
        most = end - p
        copied = []
        if copying and most >= 2 and rest == 0:
            want = min(SHORT if short else MOST, most - 1)
            copied = copied_from(prompt + said[:p], said[p], MATCHING, want)
            if len(copied) < min(want, 3):
                copied = []
        rest = max(rest - 1, 0)
        if copied:
            right = 0
            while right < len(copied) and p + 1 + right < end and copied[right] == said[p + 1 + right]:
                right += 1
            ms += copy_ms(len(copied))
            copies, drafted, taken = copies + 1, drafted + len(copied), taken + right
            p += 1 + right
            if brake:
                misses, longest, shortens = brake
                if misses(right, len(copied)):
                    if longest and (short or not shortens):
                        last_rest = min(max(2 * last_rest, 1), longest)
                        rest = last_rest
                    short = shortens
                elif not shortens or right == len(copied):
                    last_rest, short = 0, False
        else:
            owed += head_tokens
            step = max(1, int(owed))
            owed -= step
            ms += head_ms
            p += step
    return end * 1e3 / ms, copies, drafted, taken


def cases(scenarios, results):
    for task in ('rewrite-a', 'rewrite-b', 'edit', 'edit-think', 'long', 'explain', 'new', 'commit'):
        head = [s for n, s in results.items() if n.startswith(task + '-head-')]
        ring = [s for n, s in results.items() if n.startswith(task + '-c7-')]
        rounds3 = [s['by_drafts']['3'] for s in head]
        head_tokens = sum(r['tokens'] for r in rounds3) / sum(r['rounds'] for r in rounds3)
        # the last head run of the task (the first rewrite's first head run was slow, PERF-344)
        head_ms = head[-1]['by_drafts']['3']['ms_p50']
        sevens = [s['by_drafts']['7'] for s in ring if '7' in s['by_drafts']]
        seven_ms = sum(r['ms_p50'] for r in sevens) / len(sevens) if sevens else 73.0
        measured = (sum(s['tokens_per_second'] for s in head) / len(head), sum(s['tokens_per_second'] for s in ring) / len(ring), ring[0]['copied']['rounds'])
        yield task, scenarios[task + '-head-1']['prompt'], head[0]['tokens'], head_tokens, head_ms, seven_ms, measured
    # made to miss: a run of K tokens seen before, then a token never seen, over and over: each time the run comes back the rule copies what followed it last, which is not what follows now
    rng = random.Random(7)
    for run in (7, 8, 9, 10, 12):
        fixed, said = list(range(10, 10 + run)), []
        while len(said) < 3000:
            said += fixed + [1000 + rng.randrange(10 ** 6)]
        yield 'miss K=%d' % run, fixed + [5], said, 3.6, 45.0, 73.0, None
    # a table whose rows differ in two places
    said = []
    while len(said) < 3000:
        said += [20, 21, 22, 23, 24, 25, 26, 1000 + rng.randrange(10 ** 6), 27, 28, 29, 1000 + rng.randrange(10 ** 6), 30, 31]
    yield 'table rows', [20, 21, 22, 23, 24, 25, 26, 5, 27, 28, 29, 6, 30, 31], said, 3.6, 45.0, 73.0, None


def main():
    scenarios = {s['name']: s for s in json.load(open(sys.argv[1], encoding='utf-8'))}
    results = {s['name']: s for s in json.load(open(sys.argv[2], encoding='utf-8'))['scenarios']}
    print('speed against the head alone, REPLAYED (copied rounds); measured on the ring, without a brake: head and copies in tokens a second (copied rounds of the first run)')
    print('%-11s %-24s ' % ('case', 'ring: head, copies (r.)') + ' '.join('%15s' % name for name in BRAKES))
    for case, prompt, said, head_tokens, head_ms, seven_ms, measured in cases(scenarios, results):
        copy_ms = lambda d: 44.5 + (seven_ms - 44.5) * max(d - 3, 0) / 4
        plain = replay(prompt, said, head_tokens, head_ms, copy_ms, False, None)[0]
        cells = []
        for brake in BRAKES.values():
            speed, copies, _, _ = replay(prompt, said, head_tokens, head_ms, copy_ms, True, brake)
            cells.append('%7.2fx (%4d)' % (speed / plain, copies))
        ring = '%6.1f %6.1f (%3d)' % measured if measured else '-'
        print('%-11s %-24s ' % (case, ring) + ' '.join('%15s' % cell for cell in cells))


if __name__ == '__main__':
    main()
