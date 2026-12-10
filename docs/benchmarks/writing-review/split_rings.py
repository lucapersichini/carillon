"""Several users on the same 16 PCs split into smaller rings (not built): each PC holds a larger share of the model (a ring of 8:
twice today's; of 4: four times), computes a row in proportionally larger pieces (taken as 1.9 and 3.6 times today's: the router
and norms do not grow), and sends fewer messages a sum (ring of 8: a group of four then a pair, 4 messages instead of 6; ring
of 4: one group, 3 messages). Users are spread over the rings, a row a user, two lanes. Computing as measured on the lanes ring
(PERF-321). A model, not a measurement."""
from multiprocessing import Pool
from ring_sim import P, simulate
from scenarios import SETS

BASE = {2: (3.7, 4.5), 4: (7.7, 10.7), 8: (14.9, 18.7), 16: (26.4, 34.6)}   # lanes: mixer, experts ms a pass of a 16-ring
def per_row_piece(rows_in_ring):
    # per row per piece (us) on a lane of a ring of 16, interpolated over the rows a lane holds
    key = min(BASE, key=lambda r: abs(r - rows_in_ring))
    m, e = BASE[key]
    per = key / 2
    return m * 1e3 / (40 * per), e * 1e3 / (40 * per)
GROW = {16: 1.0, 8: 1.9, 4: 3.6}

def case(job):
    users, nodes, name = job
    rings = 16 // nodes
    k = users // rings
    if k < 1:
        return job, None
    m, e = per_row_piece(max(k, 2))
    lanes = 2 if k >= 2 else 1
    if k == 1:
        m, e = 8.1e3 / 80, 6.6e3 / 80     # one row, both threads on it
    q = type('Q', (P,), SETS[name])
    ends = [simulate(k, m * GROW[nodes], e * GROW[nodes], lanes=lanes, p=q, seed=s, nodes=nodes)[0] for s in (1, 2, 3)]
    # vocabulary head of the share and the choice of the tokens
    pass_ms = sum(ends) / len(ends) + 0.4 * k * (16 / nodes) + 0.5
    return job, pass_ms

if __name__ == '__main__':
    jobs = [(u, n, s) for u in (2, 4, 8, 16, 32) for n in (16, 8, 4) for s in SETS if u * n >= 16]
    with Pool(8) as pool:
        out = dict(pool.map(case, jobs))
    print('users | ring size | pass ms (A B C) | tokens/s together | each')
    for u in (2, 4, 8, 16, 32):
        for n in (16, 8, 4):
            if u * n < 16:
                continue
            v = [out[(u, n, s)] for s in SETS]
            print('%2d | %2d x%d | %s | %s | %s' % (u, n, 16 // n, ' '.join('%6.1f' % x for x in v), ' '.join('%5.0f' % (u * 1e3 / x) for x in v), ' '.join('%5.1f' % (1e3 / x) for x in v)))
