"""How much the exchange thread's own work bounds a pass: the addition of a step made as the blocking sum makes it (measured
locally: 0.3 us against 2.6), cheaper receives (batched), and both, at 1 and 2.5 Gbit/s."""
from multiprocessing import Pool
from ring_sim import P, simulate
from scenarios import SETS, MIX, EXP

def case(job):
    label, users, over, name = job
    q = type('Q', (P,), {**SETS[name], **over})
    if users == 1:
        kw = dict(rows=4, mix_us=MIX, exp_us=EXP)
    else:
        m, e = {8: (14.9e3 / 160, 18.7e3 / 160), 16: (26.4e3 / 320, 34.6e3 / 320)}[users]
        kw = dict(rows=users, mix_us=m, exp_us=e, lanes=2)
    ends = [simulate(p=q, seed=s, **kw)[0] for s in (1, 2, 3)]
    return job[:2] + (name,), sum(ends) / len(ends)

variants = [('as modelled', {}), ('addition as the blocking sum (-2.3 us a step)', {'add': 1.7}), ('receive 3.5 -> 2.0 us a datagram', {'C_rx': 2.0}),
            ('2.5 Gbit/s', {'mbps': 2500.}), ('2.5 Gbit/s + both', {'mbps': 2500., 'add': 1.7, 'C_rx': 2.0}), ('exchange thread free of its own work', {'add': 0., 'pack': 0., 'C_rx': 0.05, 'C_tx': 0.05})]
if __name__ == '__main__':
    jobs = [(l, u, o, n) for l, o in variants for u in (1, 8, 16) for n in SETS]
    with Pool(8) as pool:
        out = dict(pool.map(case, jobs))
    for l, _ in variants:
        print('%-50s ' % l + ' | '.join('%2d users: %s' % (u, ' '.join('%5.1f' % out[(l, u, n)] for n in SETS)) for u in (1, 8, 16)))
