"""What would have to change: faster cards and faster computing, one user (a round of 4 rows) and several users (lanes)."""
from multiprocessing import Pool
from ring_sim import P, simulate
from scenarios import SETS, MIX, EXP

U = {1: None, 8: (14.9e3 / 160, 18.7e3 / 160), 16: (26.4e3 / 320, 34.6e3 / 320)}
def case(job):
    users, mbps, scale, radix, name = job
    q = type('Q', (P,), {**SETS[name], 'mbps': mbps})
    if users == 1:
        kw = dict(rows=4, mix_us=MIX * scale, exp_us=EXP * scale)
    else:
        kw = dict(rows=users, mix_us=U[users][0] * scale, exp_us=U[users][1] * scale, lanes=2)
    ends = [simulate(p=q, seed=s, radix=radix, **kw)[0] for s in (1, 2, 3)]
    layers = sum(ends) / len(ends)
    if users == 1:
        # round: layers + draft head (5.4 ms of computing scaled, 2.5 ms of its exchanges) + vocabulary head and choice
        t = layers + 5.4 * scale + 2.5 * (1000 / mbps) ** 0.5 + 1.8 * scale
        return job, (layers, 3.23e3 / t)
    t = layers + (0.39 * scale) * users + 0.4
    return job, (layers, users * 1e3 / t)

combos = [(1000, 1.0, 4), (1000, 0.67, 4), (1000, 0.5, 4), (2500, 1.0, 4), (2500, 0.67, 4), (2500, 0.5, 4), (10000, 1.0, 4), (1000, 1.0, 2), (2500, 1.0, 2)]
if __name__ == '__main__':
    jobs = [(u, m, s, r, n) for u in (1, 8, 16) for m, s, r in combos for n in SETS]
    with Pool(8) as pool:
        out = dict(pool.map(case, jobs))
    print('users | Mbit/s | computing x | radix | tokens/s together (A B C) | against today (same set)')
    for u in (1, 8, 16):
        base = [out[(u, 1000, 1.0, 4, n)][1] for n in SETS]
        for m, s, r in combos:
            v = [out[(u, m, s, r, n)][1] for n in SETS]
            print('%2d | %5d | %.2f | %d | %s | %s' % (u, m, s, r, ' '.join('%5.0f' % x for x in v), ' '.join('x%.2f' % (x / b) for x, b in zip(v, base))))
