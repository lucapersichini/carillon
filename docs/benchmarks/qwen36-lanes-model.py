"""PERF-322: a model of a pass of several users on the ring of 16 computed by lanes (two threads, each its own parts), with the sums in flight, one exchange thread taking them in the parts' order and one 1 Gbit/s
card; constants as in qwen36-exchange-model.py. Checked against PERF-321's passes (8 and 16 users within 11 percent; 2 and 4 users it waits less than measured), then used to compare ways of summing by shares.
A model, not a measurement: its computing for grouped parts is assumed (0.9 with two rows a part, 0.8 with more). Usage: python qwen36-lanes-model.py"""
import heapq, itertools

MBPS, HEAD, MTU, L, C, PACK = 1000.0, 99, 1436, 20.0, 2.4, 1.0


def wire_us(payload):
    n = max(1, -(-payload // MTU))
    return (payload + n * HEAD) * 8 / MBPS, (payload / n + HEAD) * 8 / MBPS


def dgrams(p):
    return max(1, -(-p // MTU))


def steps(rows, way):
    v = rows * 2048 * 5 // 8
    if way == 'radix4':
        return [(3, v), (3, v)]
    q = rows * 2048 * 8.25 / 8
    return [(3, v // 4 + 8), (3, v // 16 + 8), (3, int(q / 16) + 8), (3, int(q / 4) + 8)]


def run(users, parts, way, comp_ms, other_ms, lanes=2, loss=1.05, stages=80):
    rows = users // parts
    plan = steps(rows, way)
    per_lane_parts = [list(range(l, parts, lanes)) for l in range(lanes)]
    # computing one part's stage on one thread, us: the pass's computing (wall, lanes side by side) over a lane's stages
    unit = comp_ms * 1e3 / (stages * len(per_lane_parts[0]))
    card = cpu = 0.0
    events, seq = [], itertools.count()
    done, ask_time = {}, {}
    next_ask = 0                          # the next global index the exchange thread takes
    ready = {}                            # global index -> time the lane had it ready

    def key_of(g):
        return (g // parts, g % parts)

    def gidx(s, p):
        return s * parts + p

    def release(now):
        nonlocal next_ask
        while next_ask in ready:
            t = max(ready.pop(next_ask), now)
            heapq.heappush(events, (t, next(seq), 'send', next_ask, 0))
            now = t
            next_ask += 1

    lane_t = [0.0] * lanes
    lane_wait = [0.0] * lanes
    lane_pos = [0] * lanes                # position in the lane's sequence of (stage, part)
    seqs = [[(s, p) for s in range(stages) for p in per_lane_parts[l]] for l in range(lanes)]
    blocked = [None] * lanes

    def advance(l):
        while lane_pos[l] < len(seqs[l]):
            s, p = seqs[l][lane_pos[l]]
            if s > 0:
                k = gidx(s - 1, p)
                if k not in done:
                    blocked[l] = k
                    return
                if done[k] > lane_t[l]:
                    lane_wait[l] += done[k] - lane_t[l]
                    lane_t[l] = done[k]
            lane_t[l] += unit
            ready[gidx(s, p)] = lane_t[l]
            lane_pos[l] += 1
            release(0.0)
        blocked[l] = None

    for l in range(lanes):
        advance(l)
    while events:
        t, _, kind, g, step = heapq.heappop(events)
        k, m = plan[step]
        n = k * dgrams(m)
        pack = PACK * rows
        if kind == 'send':
            start = max(cpu, t)
            cpu = start + n * C * loss + pack
            total, one = wire_us(m)
            card = max(card, start + pack) + k * total * loss
            heapq.heappush(events, (card + one + L, next(seq), 'recv', g, step))
        else:
            start = max(cpu, t)
            cpu = start + n * C + pack
            if step + 1 < len(plan):
                heapq.heappush(events, (cpu, next(seq), 'send', g, step + 1))
            else:
                done[g] = cpu
                for l in range(lanes):
                    if blocked[l] == g:
                        advance(l)
    end = max(max(lane_t), max(done[gidx(stages - 1, p)] for p in range(parts)))
    return end / 1e3 + other_ms, sum(lane_wait) / lanes / 1e3 + (end - max(lane_t)) / 1e3


# measured on the ring (PERF-321): users, parts, pass ms, waiting, mixer + experts (wall with lanes), other (head, argmax...)
measured = [(2, 2, 27.1, 17.1, 8.2), (4, 4, 35.7, 15.0, 18.4), (8, 8, 54.9, 17.1, 33.6), (16, 16, 94.7, 27.3, 61.0)]
print('radix 4 as measured against the model')
for users, parts, total, wait, comp in measured:
    other = total - wait - comp
    t, w = run(users, parts, 'radix4', comp, other)
    print('%2d users: measured %5.1f ms (waiting %4.1f) model %5.1f (%4.1f)' % (users, total, wait, t, w))
print('shares in flight, by parts (model)')
for users, parts, total, wait, comp in measured:
    other = total - wait - comp
    for p in sorted({users, users // 2, users // 4} - {0, 1}):
        if p < 2:
            continue
        # grouped rows compute less: as measured in one part of 8 against rows a part (about 0.7); a mild saving assumed for pairs
        factor = 1.0 if p == users else (0.9 if users // p == 2 else 0.8)
        t, w = run(users, p, 'shares', comp * factor, other)
        print('%2d users in %2d parts: model %5.1f ms (waiting %4.1f) -> %5.1f tok/s together, %4.1f each' % (users, p, t, w, users * 1e3 / t, 1e3 / t))
