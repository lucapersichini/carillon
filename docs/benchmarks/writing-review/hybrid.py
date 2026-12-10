"""Stage pass of a hypothetical pipeline of 4 stages, each a tensor-parallel group of 4 PCs holding 10 layers (a layout the
program does not have). Each PC computes per row what it computes today (same total), in 4 times larger pieces; a row takes 20
sums of one step among 4 PCs instead of 80 sums of two steps among 16. Throughput = rows of a micro-batch / stage pass; a
user's token goes through the 4 stages in turn. Pipeline stages are taken as equally heavy (a 10 percent allowance is shown)."""
from multiprocessing import Pool
from ring_sim import P, simulate
from scenarios import SETS

def job(a):
    m, setname = a
    q = type('Q', (P,), SETS[setname])
    if m == 1:      # one row, both threads on it (u2 base of PERF-321)
        mix, exp, lanes = 8.1e3 / (40 * 2) * 4, 6.6e3 / (40 * 2) * 4, 1
    else:           # a row a user in two lanes (u8 lanes of PERF-321)
        mix, exp, lanes = 14.9e3 / (40 * 4) * 4, 18.7e3 / (40 * 4) * 4, 2
    ends = [simulate(m, mix, exp, lanes=lanes, p=q, seed=s, nodes=4, stages=20)[0] for s in (1, 2, 3)]
    return a, sum(ends) / len(ends)

if __name__ == '__main__':
    jobs = [(m, s) for m in (1, 2, 4, 8) for s in SETS]
    with Pool(8) as pool:
        out = dict(pool.map(job, jobs))
    print('micro-batch rows -> stage pass ms; users (4 stages full); tokens/s together and each, +10% stage allowance, head+argmax 0.4 ms/row + 0.5 ms')
    for m in (1, 2, 4, 8):
        for s in SETS:
            stage = out[(m, s)] * 1.10 + 0.4 * m + 0.5
            users = 4 * m
            each = 1e3 / (4 * stage)
            print('m=%d users=%2d %-32s stage %6.1f ms  together %6.1f  each %5.1f' % (m, users, s, stage, users * each, each))
