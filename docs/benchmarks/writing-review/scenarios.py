"""Predictions of the calibrated ring model for candidate changes. Three parameter sets that fit the nine measured passes
(rms 4 to 8 percent) are run for every case; ranges are the spread over them. A model, not a measurement."""
import sys
from multiprocessing import Pool
from ring_sim import P, simulate

SETS = {'A (switch-port, jitter .35)': dict(L=8., wake=5., sigma=.35, rx_port=True),
        'B (emulation-like, jitter .35)': dict(L=25., wake=5., sigma=.35, rx_port=False),
        'C (low jitter .15)': dict(L=15., wake=15., sigma=.15, rx_port=False)}

# one row's piece (us) for the thread computing it, chat round of PERF-335 (mixer 16.2, experts 12.7 ms for 3.74 rows)
MIX, EXP = 16.2e3 / (40 * 3.74), 12.7e3 / (40 * 3.74)
LANE = 1.23     # a lane's piece (one thread) against a piece shared by two threads, from the lanes ring of PERF-321


def case(job):
    label, kw, setname = job
    base = SETS[setname]
    extra = dict(kw)
    over = extra.pop('over', {})
    q = type('Q', (P,), {**base, **over})
    ends = [simulate(p=q, seed=s, **extra)[0] for s in (1, 2, 3)]
    return label, setname, sum(ends) / len(ends)


def R(rows, scale=1.0, **kw):
    return dict(rows=rows, mix_us=MIX * scale, exp_us=EXP * scale, **kw)


single = [
    ('round 4 rows, as today', R(4)),
    ('round 4 rows, sums tagged (sent when ready)', R(4, tagged=True)),
    ('round 4 rows in 2 lanes (second a stage behind)', R(4, LANE, lanes=2, lane_lag=True)),
    ('  lanes + tagged', R(4, LANE, lanes=2, lane_lag=True, tagged=True)),
    ('round 4 rows, computing x0.85', R(4, .85)),
    ('round 4 rows, computing x0.70', R(4, .70)),
    ('round 4 rows, computing free (network floor)', R(4, .01)),
    ('round 4 rows in 2 parts of 2, computing x0.85', R(4, .85, parts=2)),
    ('round 4 rows, 2.5 Gbit/s', R(4, over={'mbps': 2500.})),
    ('round 4 rows, 2.5 Gbit/s, lanes', R(4, LANE, lanes=2, lane_lag=True, over={'mbps': 2500.})),
    ('round 4 rows, no resends', R(4, over={'resend': 0.0})),
    ('round 4 rows, jitter halved', R(4, over={'sigma': None})),
    ('plain token (1 row)', R(1, 0.85)),
    ('round 2 rows', R(2)),
    ('round 6 rows', R(6)),
    ('round 8 rows', R(8)),
    ('round 8 rows in 2 lanes', R(8, LANE, lanes=2, lane_lag=True)),
    ('round 16 rows', R(16)),
    ('round 16 rows in 2 lanes', R(16, LANE, lanes=2, lane_lag=True)),
]

# several users, a row a user, lanes: pieces of PERF-321
def U(n, mix_ms, exp_ms, scale=1.0, **kw):
    per = n / 2
    return dict(rows=n, mix_us=mix_ms * 1e3 / (40 * per) * scale, exp_us=exp_ms * 1e3 / (40 * per) * scale, lanes=2, **kw)

multi = []
for n, mx, ex in ((4, 7.7, 10.7), (8, 14.9, 18.7), (16, 26.4, 34.6)):
    multi += [
        ('%2d users, as today (lanes)' % n, U(n, mx, ex)),
        ('%2d users, sums tagged' % n, U(n, mx, ex, tagged=True)),
        ('%2d users, no resends' % n, U(n, mx, ex, over={'resend': 0.0})),
        ('%2d users, computing free' % n, U(n, mx, ex, 0.01)),
        ('%2d users, 2.5 Gbit/s' % n, U(n, mx, ex, over={'mbps': 2500.})),
    ]

if __name__ == '__main__':
    which = single if (len(sys.argv) < 2 or sys.argv[1] == 'single') else multi
    jobs = []
    for label, kw in which:
        for name in SETS:
            k = dict(kw)
            if k.get('over', {}).get('sigma', 0) is None:
                k['over'] = {'sigma': SETS[name]['sigma'] / 2}
            jobs.append((label, k, name))
    with Pool(8) as pool:
        out = pool.map(case, jobs)
    print('pass of the layers, ms:  ' + ' | '.join(SETS))
    for label, _ in which:
        v = [e for l, s, e in out if l == label]
        print('%-50s %s' % (label, '  '.join('%7.1f' % x for x in v)))
