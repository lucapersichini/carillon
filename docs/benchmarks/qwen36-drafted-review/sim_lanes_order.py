"""A discrete-event model of a drafted pass computed by lanes with the sums of a row a part in flight (PERF-341): each lane computes its rows of a stage in order, a row waiting for its sum of the stage before; the
thread of the exchanges sends sums in one fixed order (a sum cannot be sent before all earlier ones in the order are asked), the card takes `s` ms a sum, a sum is back `lat` ms after it left, and sums finish in order.
Orders compared: grouped by conversation (as built: every row of lane 0, then of lane 1) against interleaved (row 0 of each conversation, then row 1 ...). Calibrated roughly on PERF-340: one row a lane,
t = 9.9 ms / 60 stages, pass about 29.7 ms (2 rows). A model, not a measurement.
Usage: python -I sim_lanes_order.py"""
STAGES = 60

def run(rows, order, lanes, t, s, lat, t2=None):
    """rows: rows of each conversation; order: list of (conv, row) as sums are sent each stage; lanes: list of lists of conversations."""
    lane_of = {c: l for l, cs in enumerate(lanes) for c in cs}
    # each lane's work list per stage in the part order (the order of `order` restricted to the lane)
    work = [[p for p in order if lane_of[p[0]] == l] for l in range(len(lanes))]
    pos = [(0, 0)] * len(lanes)  # (stage, index in work)
    free = [0.0] * len(lanes)
    asked, back = {}, {}
    card = 0.0
    last_back = 0.0
    nxt = 0  # next sum to send, as an index in the global order
    glob = [(st, p) for st in range(STAGES) for p in order]
    while True:
        progressed = False
        for l in range(len(lanes)):
            st, i = pos[l]
            if st >= STAGES:
                continue
            p = work[l][i]
            if st > 0 and (st - 1, p) not in back:
                continue
            start = max(free[l], back.get((st - 1, p), 0.0))
            end = start + (t if t2 is None else t2)
            free[l] = end
            asked[(st, p)] = end
            i += 1
            if i == len(work[l]):
                st, i = st + 1, 0
            pos[l] = (st, i)
            progressed = True
        while nxt < len(glob) and glob[nxt] in asked:
            k = glob[nxt]
            send = max(card, asked[k])
            card = send + s
            b = max(card + lat, last_back)
            last_back = b
            back[k] = b
            nxt += 1
            progressed = True
        if not progressed:
            break
    return max(back.values())

def grouped(rows):
    return [(c, r) for c, n in enumerate(rows) for r in range(n)]

def inter(rows):
    return [(c, r) for r in range(max(rows)) for c, n in enumerate(rows) if r < n]

def assign(rows, nl=2):
    order = sorted(range(len(rows)), key=lambda u: -rows[u])
    load = [0] * nl
    lanes = [[] for _ in range(nl)]
    for u in order:
        l = min(range(nl), key=lambda l: load[l])
        lanes[l].append(u); load[l] += rows[u]
    return lanes

T = 9.9 / 60
print('calibration: 2 conversations, 1 row each, lanes (s, lat) -> pass ms (ring: 29.7)')
for s, lat in ((0.045, 0.29), (0.065, 0.27), (0.085, 0.24)):
    print('  s %.3f lat %.2f: %.1f' % (s, lat, run([1, 1], grouped([1, 1]), assign([1, 1]), T, s, lat)))
print()
print('%-12s %-16s | %-30s | %s' % ('rows', 'lanes loads', 'by (s, lat): grouped / interleaved ms', 'no lanes (2 threads a row, t/1.3)'))
for rows in ([3, 3], [3, 2], [3, 1], [2, 2], [2, 1], [4, 4], [2, 2, 2], [3, 3, 3], [2, 2, 1], [3, 2, 2], [2, 2, 2, 2]):
    ln = assign(rows)
    cells = []
    for s, lat in ((0.045, 0.29), (0.065, 0.27), (0.085, 0.24), (0.065, 0.6)):
        g = run(rows, grouped(rows), ln, T, s, lat)
        i = run(rows, inter(rows), ln, T, s, lat)
        cells.append('%.1f/%.1f' % (g, i))
    nolane = run(rows, grouped(rows), [list(range(len(rows)))], T / 1.3, 0.065, 0.27)
    print('%-12s %-16s | %-30s | %.1f' % (rows, [sum(rows[u] for u in l) for l in ln], '  '.join(cells), nolane))
