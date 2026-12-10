"""Several users writing WITH drafts (not built): each pass holds every user's token and its drafts, each user's rows in order in
its user's lane. Rounds = layers pass (model) + the draft heads (7.9 ms a user, a chat round of 3 drafts, PERF-335; scaled
down for fewer drafts; 'batched' assumes two users' heads share their sums and cost 60 percent) + vocabulary head 0.39 ms a row
+ 0.35 ms argmax. Tokens a round from PERF-282: 1.88, 2.55, 3.09 for 1, 2, 3 drafts."""
from multiprocessing import Pool
from ring_sim import P, simulate
from scenarios import SETS, MIX, EXP, LANE
TOKENS = {0: 1.0, 1: 1.88, 2: 2.55, 3: 3.09}
HEAD = {0: 0.0, 1: 3.7, 2: 5.9, 3: 7.9}

def case(job):
    users, drafts, name = job
    rows = users * (1 + drafts)
    q = type('Q', (P,), SETS[name])
    if users == 1:
        kw = dict(rows=rows, mix_us=MIX if rows > 1 else MIX * .85, exp_us=EXP if rows > 1 else EXP * .85)
    else:
        # two lanes, whole users to a lane
        kw = dict(rows=rows, mix_us=MIX * LANE * .95, exp_us=EXP * LANE * .95, lanes=2)
    ends = [simulate(p=q, seed=s, **kw)[0] for s in (1, 2, 3)]
    return job, sum(ends) / len(ends)

if __name__ == '__main__':
    jobs = [(u, d, n) for u in (1, 2, 3, 4, 8) for d in (0, 1, 2, 3) for n in SETS if u * (1 + d) <= 32]
    with Pool(8) as pool:
        out = dict(pool.map(case, jobs))
    print('users drafts | round ms (A B C) | tokens/s together (heads one after the other) | batched heads | each (batched)')
    for u in (1, 2, 3, 4, 8):
        for d in (0, 1, 2, 3):
            if u * (1 + d) > 32:
                continue
            rows = u * (1 + d)
            r = [out[(u, d, n)] for n in SETS]
            seq = [x + u * HEAD[d] + 0.39 * rows + 0.35 for x in r]
            bat = [x + (u * HEAD[d] * (0.6 if u > 1 else 1)) + 0.39 * rows + 0.35 for x in r]
            tps = [u * TOKENS[d] * 1e3 / x for x in seq]
            tpb = [u * TOKENS[d] * 1e3 / x for x in bat]
            print('%d %d | %s | %s | %s | %s' % (u, d, ' '.join('%6.1f' % x for x in r), ' '.join('%5.0f' % x for x in tps), ' '.join('%5.0f' % x for x in tpb), ' '.join('%5.1f' % (x / u) for x in tpb)))
