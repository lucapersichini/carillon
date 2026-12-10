"""Discrete-event simulation of one pass of the Qwen3.6 ring of 16 (writing): 16 nodes simulated one by one, each with a main
thread (or two lanes), an exchange thread and a 1 Gbit/s transmit queue; 80 sums a row in groups of four (two steps, three
messages each), sums taken in the order asked and each step completed only after every older sum completed it (as
`overlapped::sum_overlapped_among` does). Compute times per piece are drawn around the measured means with a lognormal jitter.
A MODEL, not a measurement; calibrated below against passes measured on the cloud ring.
"""
import heapq
import math
import random
import sys
from collections import deque

STAGES = 80


class P:
    mbps = 1000.0
    wire_bytes = 1379          # a row's datagram on the wire (1,280 payload + 17 header + 16 tag + 66 UDP/IP/Ethernet)
    L = 15.0                   # us from the switch to the other process, beyond the serialisation
    C_tx = 4.0                 # exchange-thread us a datagram sent (seal and send call)
    C_rx = 3.5                 # exchange-thread us a datagram received
    pack = 3.5                 # us a row rounded and packed, a step
    add = 4.0                  # us three partners' rows unpacked and added
    wake = 15.0                # us to wake the computing thread with a sum
    resend = 0.05              # share of datagrams sent twice
    rx_port = False            # whether the switch's port towards a node serialises what comes from different senders
    sigma = 0.15               # lognormal jitter of a piece's computing
    node_spread = 0.03         # node speed factors, uniform +- this


def simulate(rows, mix_us, exp_us, lanes=1, lane_lag=False, p=P, seed=1, parts=None, tagged=False, nodes=16, stages=STAGES, radix=4):
    total_bits = nodes.bit_length() - 1
    widths = []
    while sum(widths) < total_bits:
        widths.append(1 if radix == 2 else min(2, total_bits - sum(widths)))
    first_bit = [sum(widths[:i]) for i in range(len(widths))]
    fans = [(1 << w) - 1 for w in widths]
    levels = len(widths)
    """rows rows in `parts` parts (a row a part unless given). mix_us/exp_us: computing of ONE ROW's piece (mixer, experts) for the thread that
    computes it. lanes: computing streams. lane_lag: the rows are one sequence's (a round): lane l runs l stages behind lane 0
    (as the read lanes). tagged: messages carry their sum, so a sum is sent when asked whatever the order, and steps do not wait
    for older sums."""
    rnd = random.Random(seed)
    parts = parts or rows
    rows_per_part = rows // parts
    assert rows % parts == 0
    ser = p.wire_bytes * 8 / p.mbps * rows_per_part if rows_per_part == 1 else None
    # a message of several rows
    def msg(rows_in):
        payload = 1280 * rows_in
        n = max(1, math.ceil(payload / 1436))
        total = (payload + n * 99) * 8 / p.mbps
        return n, total, total / n
    n_dg, ser_all, ser_one = msg(rows_per_part)
    noise = lambda: math.exp(p.sigma * rnd.gauss(0, 1) - p.sigma * p.sigma / 2)
    speed = [1 + rnd.uniform(-p.node_spread, p.node_spread) for _ in range(nodes)]

    # which parts each lane computes, in order, and the order sums are taken by the exchange thread
    lane_of_part = {}
    if lanes == 1:
        for q in range(parts):
            lane_of_part[q] = 0
    elif lane_lag:
        per = parts // lanes
        for q in range(parts):
            lane_of_part[q] = min(q // per, lanes - 1)
    else:
        for q in range(parts):
            lane_of_part[q] = q % lanes
    lane_tasks = [[] for _ in range(lanes)]
    order = []
    if lanes == 1 or not lane_lag:
        for s in range(stages):
            for q in range(parts):
                lane_tasks[lane_of_part[q]].append((s, q))
                order.append((s, q))
    else:
        for tick in range(stages + lanes - 1):
            for l in range(lanes):
                if tick >= l and tick - l < stages:
                    for q in range(parts):
                        if lane_of_part[q] == l:
                            order.append((tick - l, q))
        for l in range(lanes):
            for s in range(stages):
                for q in range(parts):
                    if lane_of_part[q] == l:
                        lane_tasks[l].append((s, q))
    index_of = {key: k for k, key in enumerate(order)}
    total_sums = len(order)

    events = []
    seq = [0]

    def push(t, kind, node, data):
        seq[0] += 1
        heapq.heappush(events, (t, seq[0], kind, node, data))

    nic = [0.0] * nodes
    port = [0.0] * nodes
    cpu = [0.0] * nodes
    got = [dict() for _ in range(nodes)]          # (k, step) -> count
    done_step = [[0] * total_sums for _ in range(nodes)]  # steps completed by sum
    asked = [dict() for _ in range(nodes)]
    next_ask = [0] * nodes
    result = [dict() for _ in range(nodes)]
    ptr = [[0] * lanes for _ in range(nodes)]
    lane_free = [[0.0] * lanes for _ in range(nodes)]
    busy = [[False] * lanes for _ in range(nodes)]
    mixer_done = [dict() for _ in range(nodes)]   # (stage, part) computed, for the lag between lanes
    compute_time = [0.0] * nodes
    finished = [0.0] * nodes

    def send_step(node, k, j, t):
        cpu[node] = max(cpu[node], t) + p.pack * rows_per_part
        for d in range(1, fans[j] + 1):
            partner = node ^ (d << first_bit[j])
            for _ in range(n_dg):
                cpu[node] += p.C_tx
                copies = 2 if rnd.random() < p.resend else 1
                for c in range(copies):
                    start = max(nic[node], cpu[node])
                    nic[node] = start + ser_one
                    if c == 0:
                        first_out = nic[node]
                if p.rx_port:
                    s0 = max(port[partner], first_out + p.L)
                    port[partner] = s0 + ser_one
                    arrive = port[partner]
                else:
                    arrive = first_out + ser_one + p.L
                push(arrive, 'dg', partner, (k, j))

    def try_lane(node, l, t):
        if busy[node][l] or ptr[node][l] >= len(lane_tasks[l]):
            return
        s, q = lane_tasks[l][ptr[node][l]]
        if s > 0:
            k_prev = index_of[(s - 1, q)]
            if k_prev not in result[node]:
                return
            ready = result[node][k_prev] + p.wake
        else:
            ready = 0.0
        if lane_lag and l > 0 and s % 2 == 0:
            # the mixer of this stage on the lane before must be through (the recurrent state)
            prev_parts = [x for x in range(parts) if lane_of_part[x] == l - 1]
            last = prev_parts[-1]
            if (s, last) not in mixer_done[node]:
                return
            ready = max(ready, mixer_done[node][(s, last)])
        start = max(t, lane_free[node][l], ready)
        c = (mix_us if s % 2 == 0 else exp_us) * rows_per_part * noise() * speed[node]
        compute_time[node] += c / lanes
        busy[node][l] = True
        lane_free[node][l] = start + c
        push(start + c, 'computed', node, (l, s, q))

    def try_complete(node, k, t):
        """complete as many steps as can be, starting from sum k"""
        while k < total_sums:
            j = done_step[node][k]
            if j >= levels or k not in asked[node]:
                return
            if got[node].get((k, j), 0) < fans[j] * n_dg:
                return
            if not tagged and k > 0 and done_step[node][k - 1] <= j:
                return
            cpu[node] = max(cpu[node], t) + p.add * rows_per_part
            done_step[node][k] = j + 1
            if j + 1 < levels:
                send_step(node, k, j + 1, cpu[node])
            else:
                result[node][k] = cpu[node]
                push(cpu[node], 'result', node, k)
            if not tagged:
                # the sum after may now complete the same step, and this one its next
                nxt = k + 1
                if nxt < total_sums:
                    try_complete(node, nxt, t)
            if done_step[node][k] >= levels:
                return

    for node in range(nodes):
        for l in range(lanes):
            try_lane(node, l, 0.0)

    while events:
        t, _, kind, node, data = heapq.heappop(events)
        if kind == 'computed':
            l, s, q = data
            busy[node][l] = False
            ptr[node][l] += 1
            if s % 2 == 0:
                mixer_done[node][(s, q)] = t
                if lane_lag:
                    for other in range(lanes):
                        if other != l:
                            try_lane(node, other, t)
            push(t, 'ask', node, index_of[(s, q)])
            try_lane(node, l, t)
        elif kind == 'ask':
            k = data
            if tagged:
                asked[node][k] = True
                send_step(node, k, 0, t)
                try_complete(node, k, cpu[node])
            else:
                asked[node][k] = False
                while next_ask[node] < total_sums and next_ask[node] in asked[node]:
                    n_k = next_ask[node]
                    asked[node][n_k] = True
                    send_step(node, n_k, 0, t)
                    next_ask[node] += 1
                    try_complete(node, n_k, cpu[node])
        elif kind == 'dg':
            k, j = data
            cpu[node] = max(cpu[node], t) + p.C_rx
            got[node][(k, j)] = got[node].get((k, j), 0) + 1
            if got[node][(k, j)] >= fans[j] * n_dg:
                try_complete(node, k, cpu[node])
        elif kind == 'result':
            k = data
            for l in range(lanes):
                try_lane(node, l, t)
            if len(result[node]) == total_sums:
                finished[node] = t
    end = max(finished)
    if min(len(result[n]) for n in range(nodes)) != total_sums:
        raise RuntimeError('stalled: %s' % [len(result[n]) for n in range(nodes)])
    return end / 1e3, sum(compute_time) / nodes / 1e3


def run(label, rows, mix, exp, measured_layers=None, **kw):
    ends, comps = zip(*(simulate(rows, mix, exp, seed=s, **kw) for s in (1, 2)))
    end, comp = sum(ends) / len(ends), sum(comps) / len(comps)
    extra = '' if measured_layers is None else '  measured layers %6.1f' % measured_layers
    print('%-46s layers %6.1f ms  computing %5.1f  waiting %5.1f%s' % (label, end, comp, end - comp, extra))
    return end


# Measured passes (node 0, means): rows, computing of a row's piece (mixer us, experts us), lanes, layers time = mixer+experts+waiting
CASES = [
    # label, rows, mixer ms, experts ms, lanes, measured layers ms
    ('u2 base  (PERF-321)', 2, 8.1, 6.6, 1, 25.8),
    ('u4 base  (PERF-321)', 4, 16.1, 13.0, 1, 34.5),
    ('u4 lanes (PERF-321)', 4, 7.7, 10.7, 2, 33.4),
    ('u8 base  (PERF-321)', 8, 30.0, 24.1, 1, 59.9),
    ('u8 lanes (PERF-321)', 8, 14.9, 18.7, 2, 50.7),
    ('u16 base (PERF-321)', 16, 53.5, 45.7, 1, 112.2),
    ('u16 lanes (PERF-321)', 16, 26.4, 34.6, 2, 88.3),
    ('1 user, round of 4 rows (PERF-335, chat)', 4, 16.2 * 4 / 3.74, 12.7 * 4 / 3.74, 1, 35.3 * (1 + 0.5 * (4 / 3.74 - 1))),
    ('1 user, round of 4 rows (PERF-321, chat)', 4, 11.7 * 4 / 3.74, 11.7 * 4 / 3.74, 1, 30.6 * (1 + 0.5 * (4 / 3.74 - 1))),
]


def pieces(rows, mix_ms, exp_ms, lanes):
    per_lane_rows = rows / lanes
    return mix_ms * 1e3 / (40 * per_lane_rows), exp_ms * 1e3 / (40 * per_lane_rows)


def table(p=P, title=''):
    print('== ' + title)
    for label, rows, mix, exp, lanes, measured in CASES:
        m, e = pieces(rows, mix, exp, lanes)
        run(label, rows, m, e, measured, lanes=lanes, p=p)


class Calm(P):
    sigma = 0.0
    node_spread = 0.0


if __name__ == '__main__':
    what = sys.argv[1] if len(sys.argv) > 1 else 'calibrate'
    if what == 'calibrate':
        # one row, one stage alone: no computing, to compare with the sum alone measured on the ring (163 us)
        for name, p in (('no jitter', Calm),):
            end, _ = simulate(1, 0.01, 0.01, p=p, stages=80)
            print('sum of one row alone: %.0f us (ring: 163 to 165)' % (end * 1e3 / 80))
            end, _ = simulate(4, 0.01, 0.01, parts=1, p=p, stages=80)
            print('sum of four rows in one message, alone: %.0f us (ring: 447)' % (end * 1e3 / 80))
        for sigma in (0.0, 0.15, 0.3):
            q = type('Q', (P,), {'sigma': sigma})
            table(q, 'jitter sigma %.2f' % sigma)
