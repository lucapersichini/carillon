"""Deeper drafting when the head is sure (cap 3 today). Uses the certainties the ring of 16 logged for every judged draft
(PERF-292, qwen36-flight-ring-node0.json: chat, code, prose, 256 tokens each, cap 3). A draft past the third is ASSUMED to
have the third draft's certainty distribution and the same acceptance by certainty bucket. Round times: PERF-335 (fast
scenario, 1 Gbit/s) for 0..3 drafts; each further draft +9.6 ms (a further row of the pass 7.4 ms by the ring model plus
2.2 ms of the head drafting it). A simulation; nothing run."""
import json, random, sys
d = json.load(open('docs/benchmarks/qwen36-flight-ring-node0.json', encoding='utf-8'))
EDGES = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99]
bucket = lambda c: sum(c >= e for e in EDGES)
by_place = {0: [], 1: [], 2: []}
table = {}
for s in d['scenarios']:
    if s['name'] in ('c-chat', 'c-code', 'c-prose'):
        for place, cert, taken in s['head_certainty']:
            by_place[place].append((cert, taken))
            t = table.setdefault(bucket(cert), [0, 0]); t[0] += taken; t[1] += 1
chance = {b: t[0] / t[1] for b, t in table.items()}
print('judged drafts', sum(t[1] for t in table.values()), 'by place', {p: len(v) for p, v in by_place.items()})
print('acceptance by bucket', {b: round(chance[b], 2) for b in sorted(chance)})
print('share of draft-3 judged with certainty >= 0.95:', round(sum(c >= .95 for c, _ in by_place[2]) / len(by_place[2]), 2))
BASE = {0: 22.8, 1: 35.0, 2: 41.6, 3: 45.9}

def run(cap, threshold, extra=9.6, head_refused=2.0, rounds=200000, seed=1):
    rnd = random.Random(seed)
    tokens = ms = 0.0
    for _ in range(rounds):
        verified, product, right, alive, refused = 0, 1.0, 0, True, False
        for k in range(cap):
            cert, _ = rnd.choice(by_place[min(k, 2)])
            product *= chance[bucket(cert)]
            if product < threshold:
                refused = True
                break
            verified += 1
            if alive and rnd.random() < chance[bucket(cert)]:
                right += 1
            else:
                alive = False
        t = BASE[verified] if verified <= 3 else BASE[3] + (verified - 3) * extra
        if refused:
            t += head_refused
        tokens += 1 + right
        ms += t
    return 1e3 * tokens / ms, tokens / rounds

for extra in (7.0, 9.6, 12.0):
    print('\nfurther draft costs %.1f ms' % extra)
    for cap in (3, 4, 5, 7):
        best = max((run(cap, th, extra), th) for th in (0.3, 0.39, 0.5, 0.6, 0.7, 0.8, 0.9))
        at = run(cap, 0.39, extra)
        print('cap %d: at the gate\'s threshold 0.39: %5.1f tok/s (%.2f a round); best threshold %.2f: %5.1f tok/s (%.2f a round)' % (cap, at[0], at[1], best[1], best[0][0], best[0][1]))
