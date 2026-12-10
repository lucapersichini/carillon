"""Can the routed experts of the next MoE layer be read ahead? Offline, on the REAL router's choices of the Nemotron census (23 MoE layers x 4,096 consecutive tokens x 6 experts of 128; read only).
A PC of a 16-PC ring holds 24 experts of a layer (3 copies); in a pass of one row about 6 experts are computed, spread over the PCs; the layer lasts as long as the PC with the most COLD experts (the others wait). A read-ahead
in the exchange window can bring in at most B experts' up projections (5.7 MB each, 220 us holds about one). So what matters is the mean over (layer, token) of the maximum over PCs of the cold experts, with and without
the read-ahead, for predictors that use only what is known BEFORE the exchange ends: the same layer's choice for the previous token, the previous MoE layer's choice for this token, their union, the popularity so far.
Usage: python -I routed_readahead.py ROUTES_FILE"""
import sys
from collections import Counter

LAYERS, TOKENS, TOPK, OWNERS, EXPERTS = 23, 4096, 6, 16, 128
data = open(sys.argv[1], "rb").read()
assert len(data) == LAYERS * TOKENS * TOPK
chosen = [[tuple(data[(l * TOKENS + t) * TOPK:(l * TOKENS + t + 1) * TOPK]) for t in range(TOKENS)] for l in range(LAYERS)]


def holders(k, copies=3):
    return [k % OWNERS, (k + 5) % OWNERS, (k + 11) % OWNERS][:copies]

HELD = [[k for k in range(EXPERTS) if o in holders(k)] for o in range(OWNERS)]  # the experts each PC holds


def assign(distinct, copies=3):
    per = [[] for _ in range(OWNERS)]
    for k in distinct:
        o = min(holders(k, copies), key=lambda o: (len(per[o]), o))
        per[o].append(k)
    while True:
        load, busiest = max((len(per[o]), -o) for o in range(OWNERS))
        busiest = -busiest
        moved = False
        for idx, k in enumerate(per[busiest]):
            other = next((o for o in holders(k, copies) if o != busiest and len(per[o]) + 1 < load), None)
            if other is not None:
                per[busiest].pop(idx)
                per[other].append(k)
                moved = True
                break
        if not moved:
            return per


def run(name, predict, budget):
    """predict(l, t) -> a dict expert -> score (higher = more likely); each PC reads ahead the `budget` best-scored experts among those it holds."""
    base = cold = 0.0
    helped = hits = need = 0
    for l in range(LAYERS):
        for t in range(2, TOKENS):
            per = assign(list(dict.fromkeys(chosen[l][t])))
            scores = predict(l, t)
            max_base = max(len(p) for p in per)
            colds = []
            for o in range(OWNERS):
                held = HELD[o]
                guess = set(sorted((k for k in held if scores.get(k, 0) > 0), key=lambda k: -scores[k])[:budget])
                got = [k for k in per[o] if k in guess]
                hits += len(got)
                need += len(per[o])
                colds.append(len(per[o]) - len(got))
            base += max_base
            cold += max(colds)
            helped += max(colds) < max_base
    n = LAYERS * (TOKENS - 2)
    print("%-44s budget %d: layer cold experts (max over PCs) %.3f -> %.3f  (%.1f%% fewer), layers where it helps %.1f%%, per-expert hit %.1f%%" % (name, budget, base / n, cold / n, 100 * (1 - cold / base), 100 * helped / n, 100 * hits / max(need, 1)))


def prev_token(l, t):
    return {k: 1 for k in chosen[l][t - 1]}


def prev_layer(l, t):
    return {k: 1 for k in chosen[l - 1][t]} if l > 0 else {}


def both(l, t):
    s = Counter()
    for k in chosen[l][t - 1]:
        s[k] += 2
    if l > 0:
        for k in chosen[l - 1][t]:
            s[k] += 1
    return s


popularity = [Counter(k for t in range(TOKENS) for k in chosen[l][t]) for l in range(LAYERS)]


def popular(l, t):
    return popularity[l]


# recall of each predictor, the plain way: of the 6 experts of the token, how many the predictor's own top 6 or all of its set contain
for name, fn in (("previous token, same layer", prev_token), ("previous layer, same token", prev_layer), ("union (weighted)", both)):
    hit = tot = 0
    for l in range(1, LAYERS):
        for t in range(2, TOKENS):
            guess = set(fn(l, t))
            hit += sum(k in guess for k in chosen[l][t])
            tot += TOPK
    print("recall of %-30s: %.1f%% of a token's 6 experts are in its set" % (name, 100 * hit / tot))
print()
for budget in (1, 2):
    for name, fn in (("previous token, same layer", prev_token), ("previous layer, same token", prev_layer), ("union", both), ("popularity (the whole text: an upper bound)", popular)):
        run(name, fn, budget)
    print()
# a perfect predictor, for the ceiling of what a read-ahead of B experts a PC could do
oracle = lambda l, t: {k: 1 for k in chosen[l][t]}
for budget in (1, 2):
    run("ORACLE (knows the choice: the ceiling)", oracle, budget)
