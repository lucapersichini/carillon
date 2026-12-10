"""Cases for slice-vs-expert-bench: for windows of R consecutive tokens of the census's real routes, the row counts of the experts the busiest PC computes with 3 copies (balanced assignment) and of every distinct expert (the slices of a neuron-sliced PC). Usage: python -I make_cases.py ROUTES OUT"""
import random, sys
LAYERS, TOKENS, TOPK, OWNERS = 23, 4096, 6, 16
data = open(sys.argv[1], "rb").read()
def holders(k): return [k % OWNERS, (k + 5) % OWNERS, (k + 11) % OWNERS]
def assign(distinct):
    per = [[] for _ in range(OWNERS)]
    for k in distinct:
        o = min(holders(k), key=lambda o: (len(per[o]), o)); per[o].append(k)
    while True:
        load, busiest = max((len(per[o]), -o) for o in range(OWNERS)); busiest = -busiest; moved = False
        for idx, k in enumerate(per[busiest]):
            other = next((o for o in holders(k) if o != busiest and len(per[o]) + 1 < load), None)
            if other is not None:
                per[busiest].pop(idx); per[other].append(k); moved = True; break
        if not moved: return per
random.seed(5)
out = open(sys.argv[2], "w")
for R in (1, 2, 3, 4, 6, 8):
    sd = sb = 0; n = 300
    for _ in range(n):
        l = random.randrange(LAYERS); t = random.randrange(0, TOKENS - R)
        cnt = {}
        for r in range(R):
            for j in range(TOPK):
                k = data[(l * TOKENS + t + r) * TOPK + j]; cnt[k] = cnt.get(k, 0) + 1
        per = assign(list(cnt))
        busiest = max(per, key=len)
        out.write("%d copies %s slices %s\n" % (R, " ".join(str(cnt[k]) for k in busiest), " ".join(str(c) for c in cnt.values())))
        sd += len(cnt); sb += len(busiest)
    print("R=%d: distinct experts a layer %.2f, busiest PC with 3 copies %.2f" % (R, sd / n, sb / n))
