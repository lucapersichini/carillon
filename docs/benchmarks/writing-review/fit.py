import itertools, math, sys
from multiprocessing import Pool
from ring_sim import P, simulate, CASES, pieces

def one(params):
    L, wake, sigma, rx = params
    q = type('Q', (P,), {'L': L, 'wake': wake, 'sigma': sigma, 'rx_port': rx})
    a1, _ = simulate(1, 0.01, 0.01, p=type('C', (q,), {'sigma': 0.0, 'node_spread': 0.0}))
    out = []
    for label, rows, mix, exp, lanes, measured in CASES:
        m, e = pieces(rows, mix, exp, lanes)
        end, _ = simulate(rows, m, e, lanes=lanes, p=q, seed=1)
        out.append((end, measured))
    rel = [(a - b) / b for a, b in out]
    rms = math.sqrt(sum(r * r for r in rel) / len(rel))
    return params, rms, a1 * 1e3 / 80, out

if __name__ == '__main__':
    grid = list(itertools.product([8., 15., 25.], [5., 20., 40.], [0.15, 0.25, 0.35], [False, True]))
    with Pool(6) as pool:
        res = pool.map(one, grid)
    res.sort(key=lambda r: r[1])
    for params, rms, alone, out in res[:8]:
        print('L=%4.0f wake=%3.0f sigma=%.2f rxport=%s  rms %.3f  1-row alone %.0f us | ' % (*params, rms, alone) + ' '.join('%.1f/%.1f' % o for o in out))
