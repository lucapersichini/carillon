"""PERF-315: a model of one node's pass on the ring of 16 with several users writing (all nodes alike). The main thread computes the parts of every stage (40 layers: mixer, experts) and hands their partial sums
to the exchange; the node's one card sends every datagram in turn at 1 Gbit/s; the exchange thread spends C on every datagram sent or received; a step of a sum is done when its datagrams from the partners are in
(their cards send as this one does), one switch frame and L later. L and C are fitted on the sums alone measured on the ring. A model, not a measurement: it gives 12 to 18 ms a pass less waiting than the ring
showed with the sums of a row a part in flight (PERF-314). Usage: python qwen36-exchange-model.py"""
import heapq, itertools

MBPS = 1000.0              # bits per microsecond
HEAD = 99                  # bytes on the wire a datagram besides the payload (link 33, UDP 8, IP 20, Ethernet 38)
MTU_PAYLOAD = 1436
L = 20.0                   # us, latency of a step beyond the cards (fitted on the sums alone, with C)
C = 2.4                    # us of the exchange thread's time a datagram, sent or received (fitted on the sums alone)
PACK = 1.0                 # us a row packed or unpacked
STAGES = 80


def wire_us(payload):
    n = max(1, -(-payload // MTU_PAYLOAD))
    return (payload + n * HEAD) * 8 / MBPS, (payload / n + HEAD) * 8 / MBPS


def vec_bytes(rows, bits=5.0):
    return int(rows * 2048 * bits / 8)


def steps_of(rows, way, final_bits=5.0):
    """A sum as a list of steps: (messages to send in the step, bytes each)."""
    v = vec_bytes(rows)
    if way == 'radix4':                       # two steps, the whole vector to three partners
        return [(3, v), (3, v)]
    if way == 'sixteenths':                   # reduce-scatter on the two groups of four, then gather; the final pieces at final_bits
        f = vec_bytes(rows, final_bits)
        return [(3, v // 4), (3, v // 16), (3, f // 16), (3, f // 4)]
    raise ValueError(way)


def datagrams(payload):
    return max(1, -(-payload // MTU_PAYLOAD))


def alone(rows, way, **kw):
    t = 0.0
    for k, m in steps_of(rows, way, **kw):
        total, one = wire_us(m)
        t += k * total + one + L + 2 * k * datagrams(m) * C
    return t


FULL = {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}


def pass_ms(users, parts, way, compute, flight, loss=1.0, bubble=False, **kw):
    """compute: (mixer ms a pass, experts ms a pass, other ms a pass). flight: the parts' sums in flight together (else the exchange does one sum after the other). The exchange thread and the card are one each: they do one thing at a time."""
    mix, exp, other = compute
    rows = users // parts
    per = [mix * 1e3 / 40 / parts, exp * 1e3 / 40 / parts]
    plan = steps_of(rows, way, **kw)
    card = [0.0]
    cpu = [0.0]
    done = {}
    events = []
    seq = itertools.count()
    queue = []
    busy = [False]

    def handle():
        t, _, kind, key, step = heapq.heappop(events)
        k, m = plan[step]
        n = k * datagrams(m)
        pack = PACK * m / vec_bytes(1) 
        if kind == 'send':
            start = max(cpu[0], t)
            cpu[0] = start + n * C * loss + pack
            total, one = wire_us(m)
            card[0] = max(card[0], start + pack) + k * total * loss
            heapq.heappush(events, (card[0] + one + L, next(seq), 'recv', key, step))
        else:
            start = max(cpu[0], t)
            cpu[0] = start + n * C + pack * k
            if step + 1 < len(plan):
                heapq.heappush(events, (cpu[0], next(seq), 'send', key, step + 1))
            else:
                done[key] = cpu[0]
                if not flight:
                    busy[0] = False
                    if queue:
                        nxt, asked = queue.pop(0)
                        busy[0] = True
                        heapq.heappush(events, (max(asked, cpu[0]), next(seq), 'send', nxt, 0))

    def ask(key, t):
        if flight:
            heapq.heappush(events, (t, next(seq), 'send', key, 0))
        elif busy[0]:
            queue.append((key, t))
        else:
            busy[0] = True
            heapq.heappush(events, (t, next(seq), 'send', key, 0))

    def run_until(key):
        while key not in done:
            handle()

    main = 0.0
    waited = 0.0

    def take(key):
        nonlocal main, waited
        run_until(key)
        if done[key] > main:
            waited += done[key] - main
            main = done[key]

    for stage in range(STAGES):
        if bubble and stage > 0 and stage % 2 == 0 and stage // 2 in FULL:
            # as the program does at a split full layer: every part waits and attends, then every part finishes and asks
            for p in range(parts):
                take((stage - 1, p))
                main += 0.8 * per[0]
            for p in range(parts):
                main += 0.2 * per[0]
                ask((stage, p), main)
            continue
        for p in range(parts):
            if stage > 0:
                take((stage - 1, p))
            main += per[stage % 2]
            ask((stage, p), main)
    for p in range(parts):
        take((STAGES - 1, p))
    return (main / 1e3 + other, waited / 1e3)


if __name__ == '__main__':
    print('sums alone, us (measured on the ring: 1 row 157, 2 rows 266, 4 rows 440):', [round(alone(r, 'radix4')) for r in (1, 2, 4)])
    # measured (PERF-314, node 0, means of the two runs): users, parts, pass ms, exchange ms, mixer, experts
    measured = [(2, 2, 34.9, 13.5, 9.0, 7.2), (2, 1, 42.9, 25.8, 7.15, 5.7), (4, 4, 50.9, 12.1, 14.7, 14.2), (4, 2, 66.0, 27.3, 15.75, 15.75), (4, 1, 72.6, 38.5, 11.5, 13.8),
                (8, 8, 79.6, 18.7, 22.8, 23.7), (8, 2, 101.9, 36.2, 23.0, 26.8), (8, 1, 125.6, 75.0, 18.6, 19.0)]
    print('\n%-12s %18s %24s %24s %24s' % ('', 'measured pass/wait', 'model as built', 'no stall at full layers', 'and sixteenths'))
    for users, parts, total, wait, mix, exp in measured:
        other = total - wait - mix - exp
        got = pass_ms(users, parts, 'radix4', (mix, exp, other), parts > 1, loss=1.12, bubble=True)
        fix = pass_ms(users, parts, 'radix4', (mix, exp, other), parts > 1, loss=1.12)
        six = pass_ms(users, parts, 'sixteenths', (mix, exp, other), parts > 1, loss=1.12, final_bits=8.25)
        print('%d users %d p   %8.1f %6.1f   %14.1f %6.1f   %16.1f %6.1f   %16.1f %6.1f' % (users, parts, total, wait, got[0], got[1], fix[0], fix[1], six[0], six[1]))
    # 16 users, computing extrapolated from 4 and 8 users a row a part (about 3 ms of mixer and of experts a row, 20 ms besides)
    print()
    for parts, compute in ((16, (45.0, 47.0, 20.0)), (4, (36.0, 40.0, 20.0)), (2, (34.0, 38.0, 20.0))):
        for way, kw in (('radix4', {}), ('sixteenths', {'final_bits': 8.25})):
            total, wait = pass_ms(16, parts, way, compute, True, loss=1.12, **kw)
            print('16 users %2d parts %-11s pass %6.1f ms waiting %5.1f -> %5.1f tok/s together, %4.1f each' % (parts, way, total, wait, 16e3 / total, 1e3 / total))
    # PERF-316: grouped users with the parts' sums one after the other (not in flight) or in flight; computing a pass as measured grouped in one part on the ring, and extrapolated (an assumption)
    print()
    for users, one, two in ((8, (18.6, 19.0, 14.0), (20.0, 21.5, 14.0)), (16, (30.0, 36.0, 18.0), (34.0, 38.0, 20.0))):
        for parts, compute in ((1, one), (2, two)):
            for flight in ([False] if parts == 1 else [False, True]):
                for way, kw in (('radix4', {}), ('sixteenths', {'final_bits': 8.25})):
                    total, wait = pass_ms(users, parts, way, compute, flight, loss=1.12, **kw)
                    print('%2d users %d part(s) flight %-5s %-11s pass %6.1f ms waiting %5.1f -> %5.1f tok/s together, %4.1f each' % (users, parts, flight, way, total, wait, users * 1e3 / total, 1e3 / total))
