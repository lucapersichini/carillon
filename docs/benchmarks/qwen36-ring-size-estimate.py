"""PERF-348: a CALCULATION, not a measurement, of how fast the Qwen ring would write and read with 2 to 20 PCs like the ring's (4 vCPU / 16 GiB (AMD EPYC 9R14)) on its emulated 1 Gbit/s.

    python qwen36-ring-size-estimate.py qwen36-node-count-local.txt

What it is made of:
- measured on the ring of 16: a pass's computing, its time and its tokens (PERF-321, writing: one user with drafts, 4 users, 8 users) and a read's computing, sums and time a token (PERF-335, with the reading lanes);
- measured on one PC (the file given, `qwen36-node-count-local.py`): how much more one node computes with the share of 8, 4 and 2 than with that of 16, and the bytes a node sends in a pass at each size (counted);
- assumed: a pass takes `max(computing, sending) + b * min(computing, sending)`, b fitted on each measured point of 16; the sending is the bytes on the wire at 1 Gbit/s (a read's: the ring's measured time in the sums,
  scaled by the bytes). The range printed beside each figure is that of b from 0 (the two overlap wholly) to 1 (one waits for the other).

Of the ways of roadmap step R2: C leaves the PCs above the nearest power of two out; B (uneven shares, not built) gives every PC 1/N of the experts, whole key heads of the delta-net (16 of them, so some PCs hold one more
when N does not divide 16) and sums by pieces (each PC sends 2 (N - 1) / N vectors whatever N is; its rounding is not the ring's of now and its quality is not measured). B is printed for 2, 4, 8 and 16 too, where it
differs from C only by its sums: what is left of B's gain there is the sums', not the shares'. A (positions on PCs) and B's two ends (built simply, at its best) are worked out below the table.
"""

import math
import re
import statistics
import sys

HEADER, PAYLOAD = 99, 1436          # bytes on the wire of a datagram besides its payload (link, UDP, IP, Ethernet); the payload the ring sends at most
VECTOR = 1280                       # bytes of a row of 2,048 values on the 4-bit wire
SUMS = 80                           # a pass through the 40 layers
MEMORY = {16: 3, 8: 5, 4: 8, 2: 15}  # GB a PC, roadmap: 16 measured, the others derived

# The ring of 16 (node 0), ms a pass: computing (mixer + experts, head apart), the pass, tokens a pass. PERF-321, `qwen36-lanes-ring-node0.json` (the program's way now: lanes for several users), means of the two runs of each.
WRITING = {
    "1 user, drafts": dict(rows=3.76, mixer=11.7, experts=11.7, head=1.5, total=32.75, tokens=2.69),
    "4 users": dict(rows=4.0, mixer=7.7, experts=10.65, head=1.6, total=35.7, tokens=4.0),
    "8 users": dict(rows=8.0, mixer=14.95, experts=18.75, head=3.2, total=54.9, tokens=8.0),
}
# A read of 4,000 tokens with the reading lanes, ms a token of node 0 (PERF-335): computing, the time of the thread of the sums, elapsed (199.4 tokens a second).
READING = dict(compute=3.8, sums=4.2, total=1000 / 199.4)


def parse(path):
    """{(nodes, layers, rows): [(ms a pass, mixers a token, experts a token, counts)]} of the runs in `qwen36-node-count-local.py`'s output."""
    runs, key = {}, None
    for line in open(path, encoding="utf-8"):
        found = re.match(r"one node of (\d+), a pass of (\d+) token.*, (\d+) layers.*?: ([0-9.]+) ms", line)
        if found:
            nodes, rows, layers = int(found[1]), int(found[2]), int(found[3])
            key = (nodes, layers, rows)
            runs.setdefault(key, []).append([float(found[4]), None, None, None])
            continue
        found = re.search(r"per token: mixers ([0-9.]+) ms, experts ([0-9.]+) ms", line)
        if found:
            runs[key][-1][1:3] = float(found[1]), float(found[2])
        found = re.search(r"steps (\d+) messages (\d+) datagrams (\d+) bytes (\d+)", line)
        if found:
            runs[key][-1][3] = tuple(int(v) for v in found.groups())
    return runs


def wire_ms(bytes_, datagrams):
    return (bytes_ + HEADER * datagrams) * 8 / 1e9 * 1e3


def radix_bytes(nodes, rows):
    """Bytes and datagrams a node sends in the 80 sums of a pass of `rows` rows (rows * 1,280 bytes up to 16 KB: groups of four), whole rows or not."""
    vectors = {1: 0, 2: 1, 4: 3, 8: 4, 16: 6, 32: 7}[nodes]
    size = rows * VECTOR
    return SUMS * vectors * size, SUMS * vectors * math.ceil(size / PAYLOAD)


def pieces_bytes(nodes, rows):
    """The same for sums by pieces on any number of nodes: a piece to every other node, then the summed piece to every other node."""
    piece = rows * VECTOR / nodes
    return SUMS * 2 * (nodes - 1) * piece, SUMS * 2 * (nodes - 1) * max(1, math.ceil(piece / PAYLOAD))


def passes(compute, send, b):
    return max(compute, send) + b * min(compute, send)


def main():
    runs = parse(sys.argv[1])
    print("== measured on one PC: one node, 8 layers, ms a pass (least of the runs, and the middle one), by the nodes of the ring")
    ratios = {}
    for rows in (1, 4, 8, 64):
        line = []
        for nodes in (16, 8, 4, 2):
            of = runs[(nodes, 8, rows)]
            least, middle = min(r[0] for r in of), statistics.median(r[0] for r in of)
            mixer, experts = min(r[1] for r in of), min(r[2] for r in of)
            ratios[(nodes, rows)] = (least, middle, mixer, experts)
            line.append(f"{nodes:2}: {least:7.1f} ({middle:7.1f}) mixers {mixer:5.2f} experts {experts:5.2f} a token")
        print(f"{rows:3} rows | " + " | ".join(line))
    print("\n== how many times as long as with the share of 16 (least of the runs; the middle ones beside)")
    for rows in (1, 4, 8, 64):
        base = ratios[(16, rows)]
        print(f"{rows:3} rows | " + " | ".join(f"{n:2} nodes: pass {ratios[(n, rows)][0] / base[0]:4.2f} ({ratios[(n, rows)][1] / base[1]:4.2f}), mixers {ratios[(n, rows)][2] / base[2]:4.2f}, experts {ratios[(n, rows)][3] / base[3]:4.2f}" for n in (8, 4, 2)))
    if (16, 40, 8) in runs:
        for rows in (1, 8):
            forty, eight = min(r[0] for r in runs[(16, 40, rows)]), ratios[(16, rows)][0]
            late = [r[0] for r in runs[(16, 8, rows)][-2:]]
            print(f"forty layers against five times eight (16 nodes, {rows} rows): {forty:.1f} ms against {5 * min(late):.1f} (the two runs of eight beside it) and {5 * eight:.1f} (the least of all)")
    if (8, 40, 4) in runs:
        for rows in (1, 4, 8):
            both = [[r[1] + r[2] for r in runs[(nodes, 40, rows)]] for nodes in (16, 8) if (nodes, 40, rows) in runs]
            print(f"forty layers, 8 nodes against 16, {rows} rows: mixers and experts a token {min(both[1]):5.2f} against {min(both[0]):5.2f} ms, {min(both[1]) / min(both[0]):4.2f} times (eight layers: {(ratios[(8, rows)][2] + ratios[(8, rows)][3]) / (ratios[(16, rows)][2] + ratios[(16, rows)][3]):4.2f})")
    print("\n== counted: what a node sends in a pass of the 40 layers")
    for rows in (1, 4, 8, 64):
        line = []
        for nodes in (16, 8, 4, 2):
            _, _, datagrams, bytes_ = runs[(nodes, 8, rows)][0][3]
            line.append(f"{nodes:2}: {5 * bytes_ / 1e3:8.0f} KB {5 * datagrams:6} datagrams, {wire_ms(5 * bytes_, 5 * datagrams):6.1f} ms at 1 Gbit/s")
        print(f"{rows:3} rows | " + " | ".join(line))
    for rows in (1, 4, 8):
        for nodes in (16, 8, 4, 2):
            assert 5 * runs[(nodes, 8, rows)][0][3][3] == radix_bytes(nodes, rows)[0], (nodes, rows)

    # how the computing of a share grows: part -> {nodes: times the share of 16}, from the writing-sized passes (4 rows) and the reading-sized ones (64)
    def grows(rows, which, nodes):
        measured = {n: ratios[(n, rows)][which] / ratios[(16, rows)][which] for n in (16, 8, 4, 2)}
        share = 16 / nodes
        points = sorted((16 / n, v) for n, v in measured.items())
        if share <= points[0][0]:                     # fewer than a sixteenth (more than 16 nodes): along the line of the first two points
            (x0, y0), (x1, y1) = points[0], points[1]
        else:
            (x0, y0), (x1, y1) = next(((a, b) for a, b in zip(points, points[1:]) if share <= b[0]), (points[-2], points[-1]))
        return y0 + (y1 - y0) * (share - x0) / (x1 - x0)

    def compute_write(case, nodes, whole_heads):
        c = WRITING[case]
        heads_nodes = 16 / math.ceil(16 / nodes) if whole_heads else nodes
        return c["mixer"] * grows(4, 2, heads_nodes) + c["experts"] * grows(4, 3, nodes) + c["head"] * 16 / nodes

    def writing(case, nodes, way, speed=1.0):
        c = WRITING[case]
        base_compute, base_send = compute_write(case, 16, False), wire_ms(*radix_bytes(16, c["rows"]))
        b = (c["total"] - max(base_compute, base_send)) / base_send if base_send < base_compute else (c["total"] - base_send) / base_compute
        compute = compute_write(case, nodes, way == "B") / speed
        send = wire_ms(*(radix_bytes(nodes, c["rows"]) if (way == "C" or nodes in (1,)) else pieces_bytes(nodes, c["rows"])))
        if nodes == 1:
            send = 0.0
        # the fit is at the ring's computing: b is a share of the shorter of the two
        scale = c["tokens"] * 1000
        return scale / passes(compute, send, b), scale / passes(compute, send, 1.0), scale / passes(compute, send, 0.0), compute, send, b

    def reading(nodes, way, speed=1.0, grouped=False):
        heads_nodes = 16 / math.ceil(16 / nodes) if way == "B" else nodes
        # at 16 the lanes' computing is half mixers, half experts (PERF-335's read without lanes: 2.6 and 2.6)
        compute = READING["compute"] / 2 * (grows(64, 2, heads_nodes) + grows(64, 3, nodes)) / speed
        if way == "B":
            ratio = (2 * (nodes - 1) / nodes) / 2.75          # against the halved sums of 16: 2.75 vectors
        elif grouped:
            ratio = {2: 1, 4: 3, 8: 4, 16: 6, 32: 7}[nodes] / 6
        else:
            ratio = {2: 1, 4: 2, 8: 2.5, 16: 2.75, 32: 2.875}[nodes] / 2.75
        send = READING["sums"] * ratio
        base_b = (READING["total"] - max(READING["compute"], READING["sums"])) / min(READING["compute"], READING["sums"])
        return 1000 / passes(compute, send, base_b), 1000 / passes(compute, send, 1.0), 1000 / passes(compute, send, 0.0), compute, send, base_b

    print("\n== check: the model at 16 gives the measured points back (b fitted on each)")
    for case, c in WRITING.items():
        speed = writing(case, 16, "C")
        print(f"{case:16} {speed[0]:6.1f} tokens/s (measured {c['tokens'] / c['total'] * 1000:6.1f}), computing {speed[3]:5.1f} ms, sending {speed[4]:5.1f} ms, b {speed[5]:4.2f}")
    r = reading(16, "C")
    print(f"{'reading':16} {r[0]:6.1f} tokens/s (measured  199.4), computing {r[3]:4.2f} ms, sums {r[4]:4.2f} ms a token, b {r[5]:4.2f}")
    print("== check across points: each writing case predicted with b fitted on the others (16 nodes)")
    fitted = {case: writing(case, 16, "C")[5] for case in WRITING}
    for case, c in WRITING.items():
        compute, send = compute_write(case, 16, False), wire_ms(*radix_bytes(16, c["rows"]))
        b = statistics.mean(v for other, v in fitted.items() if other != case)
        print(f"{case:16} {c['tokens'] * 1000 / passes(compute, send, b):6.1f} tokens/s against {c['tokens'] / c['total'] * 1000:6.1f} measured")

    print("\n== ESTIMATE, PCs like the ring's, 1 Gbit/s. tokens a second (all users together), [one waits for the other .. wholly overlapped]")
    names = list(WRITING)
    print(f"{'PCs':>3} | way | nodes | GB a PC | " + " | ".join(f"writing, {n:15}" for n in names) + " | reading (4,000 tokens)")
    for pcs in range(2, 21):
        used = max(p for p in (2, 4, 8, 16) if p <= pcs)
        rows_ = [("C", used)] + ([("B", pcs)] if pcs <= 16 else [])
        for way, nodes in rows_:
            memory = MEMORY.get(nodes, None)
            memory = f"{memory:2}" if memory else f"~{round(1.3 + 27 / nodes):2}"
            cells = []
            for case in names:
                v = writing(case, nodes, way)
                cells.append(f"{v[0]:6.0f} [{v[1]:4.0f}..{v[2]:4.0f}]      ")
            v, g = reading(nodes, way), reading(nodes, way, grouped=True) if way == "C" else None
            read = f"{v[0]:5.0f} [{v[1]:4.0f}..{v[2]:4.0f}]" + (f", sums by groups {g[0]:4.0f}" if g else "")
            print(f"{pcs:3} |  {way}  |  {nodes:3}  |   {memory:>3}   | " + " | ".join(cells) + " | " + read)
    print("(more than 16 PCs: the engine has no share smaller than a sixteenth; the PCs above 16 are a second ring or spares)")
    v32 = [writing(case, 32, "C")[0] for case in names]
    print(f"if a sixteenth could be halved (it cannot: 16 heads), 32 nodes: writing {', '.join(f'{v:.0f}' for v in v32)}; reading {reading(32, 'C')[0]:.0f} (sums by groups {reading(32, 'C', grouped=True)[0]:.0f})")

    # B's two ends: built simply (whole key heads; the sums of the nearest power of two below, the PCs above it handing their vector to one of them before and taking the result after: one vector more) and at its best
    # (the delta-net's work split as evenly as the experts', which 16 key heads do not allow today; sums by pieces)
    def uneven(case, nodes, best):
        c, low = WRITING[case], max(p for p in (2, 4, 8, 16) if p <= nodes)
        compute = compute_write(case, nodes, not best)
        if best:
            send = wire_ms(*pieces_bytes(nodes, c["rows"]))
        else:
            more = radix_bytes(2, c["rows"])
            base = radix_bytes(low, c["rows"])
            send = wire_ms(base[0] + (more[0] if nodes != low else 0), base[1] + (more[1] if nodes != low else 0))
        written = c["tokens"] * 1000 / passes(compute, send, writing(case, 16, "C")[5])
        heads_nodes = nodes if best else 16 / math.ceil(16 / nodes)
        compute = READING["compute"] / 2 * (grows(64, 2, heads_nodes) + grows(64, 3, nodes))
        halved = {2: 1, 4: 2, 8: 2.5, 16: 2.75}
        vectors = 2 * (nodes - 1) / nodes if best else halved[low] + (1 if nodes != low else 0)
        read = 1000 / passes(compute, READING["sums"] * vectors / 2.75, reading(16, "C")[5])
        return written, read

    print("\n== uneven shares (B), from built simply to at its best, beside leaving the spare PCs out (C): writing, 1 user with drafts | writing, 8 users | reading, tokens a second")
    for pcs in (3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15):
        used = max(p for p in (2, 4, 8, 16) if p <= pcs)
        cells = []
        for case in ("1 user, drafts", "8 users"):
            cells.append(f"C {writing(case, used, 'C')[0]:4.0f}  B {uneven(case, pcs, False)[0]:4.0f} .. {uneven(case, pcs, True)[0]:4.0f}")
        cells.append(f"C {reading(used, 'C')[0]:4.0f}  B {uneven('1 user, drafts', pcs, False)[1]:4.0f} .. {uneven('1 user, drafts', pcs, True)[1]:4.0f}")
        print(f"{pcs:3} PCs | " + " | ".join(cells))

    # A: positions on PCs, in runs as equal as they can be; the fullest PC computes its positions one after the other, and its card sends what its positions send to positions on other PCs
    def positions_on(pcs, positions, case, proportional):
        c, most = WRITING[case], math.ceil(positions / pcs)
        place = [p * pcs // positions for p in range(positions)]
        groups = [(0, 4), (2, positions // 4)]          # (first bit, members) of the two steps of 8 and of 16
        off = [0] * pcs
        for p in range(positions):
            for bit, members in groups:
                off[place[p]] += sum(1 for d in range(1, members) if place[p ^ (d << bit)] != place[p])
        whole = (c["mixer"] + c["experts"] + c["head"])
        one = whole * 16 / positions if proportional else compute_write(case, positions, False)
        size = c["rows"] * VECTOR
        send = wire_ms(SUMS * max(off) * size, SUMS * max(off) * math.ceil(size / PAYLOAD))
        return c["tokens"] * 1000 / passes(most * one, send, writing(case, 16, "C")[5]), max(off)

    def left_out(pcs, case, proportional):
        c, used = WRITING[case], max(p for p in (2, 4, 8, 16) if p <= pcs)
        compute = (c["mixer"] + c["experts"] + c["head"]) * 16 / used if proportional else compute_write(case, used, False)
        return c["tokens"] * 1000 / passes(compute, wire_ms(*radix_bytes(used, c["rows"])), writing(case, 16, "C")[5]), used

    print("\n== A (8 or 16 positions on M PCs, the better of the two) against C, writing, 1 user with drafts, tokens a second: as measured on the one PC | computing in proportion to the share")
    for pcs in (3, 5, 6, 7, 9, 11, 12, 13, 15):
        cells = []
        for proportional in (False, True):
            best = max((positions_on(pcs, p, "1 user, drafts", proportional) + (p,) for p in (8, 16) if p > pcs), key=lambda v: v[0])
            c = left_out(pcs, "1 user, drafts", proportional)
            cells.append(f"A {best[0]:4.0f} ({best[2]:2} positions, the fullest PC sends {best[1]:2} vectors a sum) C {c[0]:4.0f} ({c[1]:2} PCs)")
        print(f"{pcs:3} PCs | " + " | ".join(cells))

    print("\n== if the computing grew in proportion to the share (16 / N), not as measured on the one PC (writing 1 user with drafts | writing 8 users | reading, tokens a second, way C)")
    for n in (2, 4, 8, 16):
        cells = []
        for name in ("1 user, drafts", "8 users"):
            case = WRITING[name]
            cells.append(case["tokens"] * 1000 / passes((case["mixer"] + case["experts"] + case["head"]) * 16 / n, wire_ms(*radix_bytes(n, case["rows"])), writing(name, 16, "C")[5]))
        cells.append(1000 / passes(READING["compute"] * 16 / n, reading(n, "C")[4], reading(16, "C")[5]))
        print(f"{n:2} nodes | " + " | ".join(f"{v:5.0f}" for v in cells))

    print("\n== the same with PCs that compute faster or slower than the ring's (writing, 1 user with drafts / reading, tokens a second)")
    print(f"{'PCs compute':>14} | " + " | ".join(f"{n:2} nodes       " for n in (2, 4, 8, 16)) + " | 32 (not possible)")
    for speed in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
        cells = [f"{writing('1 user, drafts', n, 'C', speed)[0]:5.0f} / {reading(n, 'C', speed)[0]:4.0f}  " for n in (2, 4, 8, 16, 32)]
        print(f"{speed:12.1f} x | " + " | ".join(cells))


if __name__ == "__main__":
    main()
