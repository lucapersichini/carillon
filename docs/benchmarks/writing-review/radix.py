from multiprocessing import Pool
from ring_sim import P, simulate
from scenarios import SETS, MIX, EXP, LANE

def case(job):
    label, kw, name = job
    q = type('Q', (P,), SETS[name])
    ends = [simulate(p=q, seed=s, **kw)[0] for s in (1, 2, 3)]
    return label, name, sum(ends) / len(ends)

cases = [('round 4 rows radix 4 (today)', dict(rows=4, mix_us=MIX, exp_us=EXP)),
         ('round 4 rows radix 2 (4 steps, 1 message; rounds twice more)', dict(rows=4, mix_us=MIX, exp_us=EXP, radix=2)),
         ('round 4 rows radix 2, lanes tagged', dict(rows=4, mix_us=MIX * LANE, exp_us=EXP * LANE, radix=2, lanes=2, lane_lag=True, tagged=True)),
         ('8 users lanes radix 4', dict(rows=8, mix_us=14.9e3 / 160, exp_us=18.7e3 / 160, lanes=2)),
         ('8 users lanes radix 2', dict(rows=8, mix_us=14.9e3 / 160, exp_us=18.7e3 / 160, lanes=2, radix=2)),
         ('16 users lanes radix 4', dict(rows=16, mix_us=26.4e3 / 320, exp_us=34.6e3 / 320, lanes=2)),
         ('16 users lanes radix 2', dict(rows=16, mix_us=26.4e3 / 320, exp_us=34.6e3 / 320, lanes=2, radix=2)),
         ('plain token radix 4', dict(rows=1, mix_us=MIX * .85, exp_us=EXP * .85)),
         ('plain token radix 2', dict(rows=1, mix_us=MIX * .85, exp_us=EXP * .85, radix=2))]

if __name__ == '__main__':
    jobs = [(l, k, n) for l, k in cases for n in SETS]
    with Pool(8) as pool:
        out = pool.map(case, jobs)
    for label, _ in cases:
        print('%-62s %s' % (label, '  '.join('%7.1f' % e for l, s, e in out if l == label)))
