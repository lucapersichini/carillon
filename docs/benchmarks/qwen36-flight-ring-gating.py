"""PERF-292 (python qwen36-flight-ring-gating.py qwen36-flight-ring-node0.json): what drafting by the head's certainty would have given, replayed on the logged drafts of the ring run (node 0): the same rounds, a draft kept only while the certainties so far are at least a threshold.

The time of a round is modelled from the same run (chat, 1 Gbit/s emulated, 4-bit wire, rows' sums in flight): a lone token 22.4 ms, a verification of 1, 2, 3 drafts 30.5, 38.4, 47.7 ms, and 3.4 ms of the head's drafting for every draft made.
"""
import json
import sys

d = json.load(open(sys.argv[1], encoding='utf-8'))
S = {s['name']: s for s in d['scenarios']}
PLAIN, VERIFY, HEAD = 22.4, [22.4, 30.5, 38.4, 47.7], 3.4


def rounds_of(entries):
    rounds, now = [], []
    for place, certain, taken in entries:
        if place == 0 and now:
            rounds.append(now)
            now = []
        now.append((certain, taken))
    if now:
        rounds.append(now)
    return rounds


def run(rounds, depth_of):
    tokens, ms = 0, 0.
    for r in rounds:
        # the head drafts one by one; the policy says how many it verifies
        depth = depth_of(r)
        made = min(3, depth + 1) if depth < 3 else 3
        accepted = 0
        for _, taken in r[:depth]:
            if not taken:
                break
            accepted += 1
        tokens += 1 + accepted
        ms += VERIFY[depth] + (HEAD * made if depth > 0 or made > 0 else 0)
        if depth == 0:
            # nothing to verify: a lone token, and the draft made to learn the certainty was wasted
            ms += 0
    return tokens, ms


def prefix_depth(threshold):
    def depth(r):
        k = 0
        for certain, _ in r[:3]:
            if certain >= threshold:
                k += 1
            else:
                break
        return k
    return depth


def line(name, rounds):
    out = []
    for label, f in [('no drafts', lambda r: 0), ('always 1', lambda r: 1), ('always 2', lambda r: 2), ('always 3', lambda r: 3)] + [('certainty>=%.2f' % t, prefix_depth(t)) for t in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99)]:
        if label == 'no drafts':
            tokens, ms = len(rounds), len(rounds) * PLAIN
        else:
            tokens, ms = run(rounds, f)
        out.append((label, tokens, ms))
    base = out[0][1] * 1000 / out[0][2] if out[0][2] else 0
    print('%s: %d rounds' % (name, len(rounds)))
    for label, tokens, ms in out:
        print('   %-18s %5.1f tokens a second (%.2f tokens a round, %.1f ms a round)' % (label, tokens * 1000 / ms, tokens / len(rounds), ms / len(rounds)))


pooled = []
for name in ('c-chat', 'c-code', 'c-prose'):
    r = rounds_of(S[name]['head_certainty'])
    pooled += r
    line(name, r)
line('all three', pooled)

# how often each certainty is taken, all positions
print()
allc = [x for name in ('c-chat', 'c-code', 'c-prose') for x in S[name]['head_certainty']]
for lo, hi in [(0, .5), (.5, .8), (.8, .9), (.9, .99), (.99, 1.01)]:
    b = [x for x in allc if lo <= x[1] < hi]
    print('certainty %.2f to %.2f: %d drafts, %d taken (%.0f%%)' % (lo, min(hi, 1), len(b), sum(1 for x in b if x[2]), 100 * sum(1 for x in b if x[2]) / max(1, len(b))))
