from multiprocessing import Pool
from ring_sim import P, simulate
from scenarios import SETS

U = {8: (14.9e3 / 160, 18.7e3 / 160), 16: (26.4e3 / 320, 34.6e3 / 320)}
def case(job):
    users, label, over, scale, radix, name = job
    q = type('Q', (P,), {**SETS[name], **over})
    ends = [simulate(rows=users, mix_us=U[users][0] * scale, exp_us=U[users][1] * scale, lanes=2, p=q, seed=s, radix=radix)[0] for s in (1, 2, 3)]
    return job[:2] + (name,), users * 1e3 / (sum(ends) / 3 + 0.39 * users * scale + 0.4)

cheap = {'add': 1.7, 'C_rx': 2.0}
combos = [('today', {}, 1.0, 4), ('2.5 Gbit/s, cheaper exchange, radix 2', {'mbps': 2500., **cheap}, 1.0, 2), ('2.5 Gbit/s, cheaper exchange, computing x0.67', {'mbps': 2500., **cheap}, 0.67, 4),
          ('2.5 Gbit/s, cheaper exchange, radix 2, computing x0.67', {'mbps': 2500., **cheap}, 0.67, 2), ('10 Gbit/s, cheaper exchange, computing x0.67', {'mbps': 10000., **cheap}, 0.67, 4)]
if __name__ == '__main__':
    jobs = [(u, l, o, s, r, n) for u in (8, 16) for l, o, s, r in combos for n in SETS]
    with Pool(8) as pool:
        out = dict(pool.map(case, jobs))
    for u in (8, 16):
        for l, *_ in combos:
            v = [out[(u, l, n)] for n in SETS]
            print('%2d users %-58s %s | %s' % (u, l, ' '.join('%5.0f' % x for x in v), ' '.join('x%.2f' % (x / out[(u, 'today', n)]) for x, n in zip(v, SETS))))
