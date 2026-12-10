"""A round of 4 rows after 16,000 tokens (split attention; computing of PERF-335, node 0: mixer 34.1, experts 12.8 ms for 3.61
rows) in other layouts. Computing a row grouped with others is taken from one laptop node at 16,000 (PERF-332's sweep: mixer
1.82 alone, 1.16 among two, 1.01 among four; experts 0.57, 0.44, 0.38). The split's table sums are not modelled. A model."""
from multiprocessing import Pool
from ring_sim import P, simulate
from scenarios import SETS

MIX, EXP = 34.1e3 / (40 * 3.61), 12.8e3 / (40 * 3.61)
G = {1: (1.0, 1.0), 2: (1.155 / 1.817, 0.437 / 0.573), 4: (1.007 / 1.817, 0.382 / 0.573)}

def case(job):
    label, kw, name = job
    q = type('Q', (P,), SETS[name])
    return label, name, sum(simulate(p=q, seed=s, **kw)[0] for s in (1, 2, 3)) / 3

cases = [('a row a part (today)', dict(rows=4, mix_us=MIX, exp_us=EXP)),
         ('two parts of two rows', dict(rows=4, parts=2, mix_us=MIX * G[2][0], exp_us=EXP * G[2][1])),
         ('one part of four rows', dict(rows=4, parts=1, mix_us=MIX * G[4][0], exp_us=EXP * G[4][1])),
         ('a row a part, mixer 4 ms a row less (queries exchanged, not modelled sums)', dict(rows=4, mix_us=MIX - 4000 / 40, exp_us=EXP))]
if __name__ == '__main__':
    with Pool(6) as pool:
        out = pool.map(case, [(l, k, n) for l, k in cases for n in SETS])
    for l, _ in cases:
        print('%-76s %s' % (l, '  '.join('%6.1f' % e for a, n, e in out if a == l)))
