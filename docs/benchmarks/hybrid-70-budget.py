"""What 70 tokens a second needs, from the idle-laptop emulator run and the measured sync costs (all DERIVED; the inputs are labelled).
Usage: python -I hybrid-70-budget.py (the output is in hybrid-70-budget-results.txt)
Inputs
  owner ms a pass, S5 (3 copies, zero neurons skipped, position split), idle run, measured scenario: 1 row 11.7, 6 rows 37.8 (32,768 positions: 11.5 / 37.7)   [emulator, scaled to the ring]
  per expert on the busiest owner: 5.7 ms a pass for each unit of 'mean busiest-owner experts a layer'                                                    [difference S3-S5 of the same run / the exact counts]
  network side at 16 lanes, 1 row: syncs 9.2 + wire 4.3 + hub and peer 4.0 = 17.5 ms; each further row 4.0 ms (wire)                                    [PERF-165 scaled to 52 exchanges; one extra row = 58-62 us a sync, PERF-160]
  sync cost by lanes (star, no work, p50, us): 4 -> 75, 8 -> 114 (mid of 105-123), 16 -> 154 (mid of 147-161)                                           [PERF-160, Qwen ring nodes]
"""
import itertools

OWNER_1, OWNER_6 = 11.7, 37.8
SYNC_MS_16, WIRE_MS_16, PEER_MS, ROW_MS_16 = 9.2, 4.3, 4.0, 4.0
SYNC_US = {4: 75.0, 8: 114.0, 16: 154.0}
BUDGET = 1000.0 / 70.0  # 14.29 ms a token at 70 tokens a second


def owner_ms(rows):
    return OWNER_1 + (OWNER_6 - OWNER_1) * (rows - 1) / 5.0  # linear between the two measured points


def total_ms(rows, lanes=16, bandwidth=1.0, micro=0.0, slices=False):
    sync = SYNC_MS_16 * SYNC_US[lanes] / SYNC_US[16]
    wire = WIRE_MS_16 * lanes / 16.0
    row = ROW_MS_16 * lanes / 16.0
    owner = owner_ms(rows) * (16.0 / lanes) / bandwidth
    if slices:  # neuron-sliced experts: busiest owner holds d/16 of each distinct expert instead of 1.01 / 2.19 (see the text); +1.4 ms of returns at one row
        saving = 3.6 + (4.5 - 3.6) * (rows - 1) / 5.0
        extra = 1.4 * max(0.0, (6 - rows)) / 5.0
        owner = max(owner - saving * (16.0 / lanes) / bandwidth, 0.0)
        wire += extra
    return sync + wire + PEER_MS + row * (rows - 1) + owner - micro


def accept_needed(rows, **kw):
    return total_ms(rows, **kw) / BUDGET


def position_rate(accepted, rows):  # geometric acceptance p with (1 - p^rows) / (1 - p) = accepted
    if accepted >= rows:
        return None
    lo, hi = 0.0, 0.9999
    for _ in range(80):
        mid = (lo + hi) / 2
        a = (1 - mid ** rows) / (1 - mid) if mid < 1 else rows
        lo, hi = (mid, hi) if a < accepted else (lo, mid)
    return (lo + hi) / 2


STACKS = [
    ("A  today's model: 16 lanes, S5 (copies, zero skip, split)", dict()),
    ("B  A + exact software items (-4.5 ms a pass, not built)", dict(micro=4.5)),
    ("C  B on 8 lanes, nodes with 1.5x the bandwidth (assumed)", dict(micro=4.5, lanes=8, bandwidth=1.5)),
    ("D  B on 8 lanes, nodes with 2x the bandwidth (assumed)", dict(micro=4.5, lanes=8, bandwidth=2.0)),
    ("E  B on 4 lanes, nodes with 2x the bandwidth (assumed, 62 GB/s)", dict(micro=4.5, lanes=4, bandwidth=2.0)),
    ("F  B on 4 lanes, nodes with 4x the bandwidth (assumed, 16 cores, 100+ GB/s)", dict(micro=4.5, lanes=4, bandwidth=4.0)),
]
# (neuron-sliced experts were MEASURED afterwards in the emulator and are not a lever: 1 row = the 3 copies, 6 rows = 20 percent slower than the copies; slices=True is kept only to reproduce the first version of this table)
print("budget for 70 tokens a second: %.1f ms a token\n" % BUDGET)
print("%-82s %7s %9s | accepted a pass needed (and per-position rate p) at rows =" % ("stack", "1 row", "tok/s"))
print("%-82s %7s %9s | %s" % ("", "ms", "plain", "   ".join("%d" % r for r in (2, 3, 4, 6, 8))))
for name, kw in STACKS:
    t1 = total_ms(1, **kw)
    cells = []
    for r in (2, 3, 4, 6, 8):
        a = accept_needed(r, **kw)
        p = position_rate(a, r)
        cells.append("%.1f(%s)" % (a, "-" if p is None else "%.2f" % p))
    print("%-82s %7.1f %9.1f | %s" % (name, t1, 1000.0 / t1, "  ".join(cells)))

print("\nReference: code that repeats was taken as 3.5 accepted of 6 rows (p about %.2f); 'ordinary text' with a 0.6B draft on Qwen: 2.6 to 3.4 of 6 (p %.2f to %.2f)" % (position_rate(3.5, 6), position_rate(2.6, 6), position_rate(3.4, 6)))
print("Tokens a second at 6 rows with 3.5 accepted, by stack:")
for name, kw in STACKS:
    print("  %-80s %5.1f" % (name, 3.5 / total_ms(6, **kw) * 1000.0))
print("\nCeiling of the 16-lane star whatever the owner does (owner = 0, one row): %.1f tok/s" % (1000.0 / (SYNC_MS_16 + WIRE_MS_16 + PEER_MS)))

def bandwidth_needed(lanes, rows, accepted, micro=4.5):
    lo, hi = 0.2, 64.0
    for _ in range(60):
        mid = (lo + hi) / 2
        rate = accepted / total_ms(rows, lanes=lanes, bandwidth=mid, micro=micro) * 1000.0
        lo, hi = (mid, hi) if rate < 70.0 else (lo, mid)
    return hi


print("\nBandwidth of a node, in multiples of today's 4 vCPU / 32 GiB (AMD EPYC 9R14) (31 GB/s for an expert), that gives 70 tokens a second with the exact software items (B):")
for lanes in (16, 8, 4):
    print("  %2d lanes: plain (1 row) %s | 6 rows with 3.5 accepted %s | 6 rows with 3.0 accepted %s | 4 rows with 3.0 accepted %s" % (
        lanes,
        *("%.1fx" % bandwidth_needed(lanes, r, a) if bandwidth_needed(lanes, r, a) < 63 else "never" for r, a in ((1, 1.0), (6, 3.5), (6, 3.0), (4, 3.0))),
    ))

# ---- The same model on the network of ordinary PCs (PERF-178). The cloud ring's numbers are for nodes of one placement group; a home or office network has a longer round trip and a much slower NIC at the hub.
# DERIVED from the model's own figures: the hub moves about 9.6 MB through its NIC for the first row of a pass and 8.9 MB for each further row (4.3 and 4.0 ms of wire at the 0.45 us/KB that the four-agent review fitted, about 2.2 GB/s); a sync is 52 x (round trip + 117 us of lanes and software) (177 us at the cloud's 60 us round trip, PERF-130).
# ASSUMED, not measured: the round trips of a wired LAN (200 us) and of WiFi (3,000 us), and the NICs' payload rates (10 GbE 1.1, 2.5 GbE 0.28, 1 GbE 0.11 GB/s). The star through one hub is the project's shape; other shapes change the bytes at the busiest NIC.
HUB_MB_FIRST, HUB_MB_ROW, LANES_FIXED_US = 9.6, 8.9, 117.0


def lan_total_ms(rows, rtt_us, nic_gb_s):
    sync = 52 * (rtt_us + LANES_FIXED_US) / 1000.0
    wire = (HUB_MB_FIRST + HUB_MB_ROW * (rows - 1)) / nic_gb_s  # MB over GB/s is milliseconds
    return sync + wire + PEER_MS + owner_ms(rows)


print("\nThe same model on the network of ordinary PCs (derived from the model's bytes; the round trips and NIC rates are assumed). Tokens a second, 16 owners as a star, owner as S5:")
print("%-34s %9s %9s %9s | %s" % ("network (round trip, NIC)", "sync ms", "1 row", "6 rows", "(6 rows = 3.5 accepted of 6)"))
for name, rtt, nic in (
    ("cloud ring (60 us, 2.2 GB/s)", 60.0, 2.2),
    ("wired LAN, 10 GbE (200 us)", 200.0, 1.1),
    ("wired LAN, 2.5 GbE (200 us)", 200.0, 0.28),
    ("wired LAN, 1 GbE (200 us)", 200.0, 0.11),
    ("WiFi, 1 GbE class (3,000 us)", 3000.0, 0.11),
):
    t1, t6 = lan_total_ms(1, rtt, nic), lan_total_ms(6, rtt, nic)
    print("%-34s %9.1f %9.1f %9.1f |" % (name, 52 * (rtt + LANES_FIXED_US) / 1000.0, 1000.0 / t1, 3.5 / t6 * 1000.0))

# ---- Which shape of the exchange is near the best on EVERY network (PERF-179: the owner wants an optimization that does not depend on the network the PCs use). A node pays for its bytes twice, as NIC time (in and out overlap on a full-duplex NIC, except the phases of a star or a tree) and as CPU time for what it sends and receives; the larger of the two counts.
# A layer's exchange is an all-reduce of a vector of V = 5.4 KB a row among 16 PCs. Each shape pays two things any network charges for: sequential one-way latencies (RTT/2 each) and bytes through its busiest NIC (in and out run at the same time on a full-duplex NIC, except at a star's hub, whose gather and broadcast are two phases).
# DERIVED, constants: 5.5 us of CPU for each lane the busiest node serves (PERF-130), 29 us of software for each sequential step (the star's 177 us at a 60 us round trip = 60 + 16 x 5.5 + 29), V = 5.4 KB (the 8.9 MB a row the model's wire time implies = 52 layers x 32 vectors x 5.4 KB). ASSUMED: the networks (as above) and that a step of a butterfly costs the same 29 us of software as a star's (the fan's thread handoff measured locally was 75 to 130 us: the table is also printed with 100).
V_KB = 5.4
P = 16
CPU_GB_S = 2.2  # the rate at which a node handles bytes it sends and receives (the 0.45 us/KB fitted at the hub: CPU, copies, framing); the cloud NIC is no faster than this
SHAPES = (
    # name, sequential one-way latencies, lanes the busiest node serves in all, bytes through the busiest node's NIC with the phases that cannot overlap added (multiples of V), bytes the busiest node sends AND receives (CPU)
    ("star through one hub (today)", 2, 16, 32, 32),
    ("all-to-all, no hub (PERF-160)", 1, 15, 15, 30),
    ("4 x 4 tree", 4, 12, 8, 8),
    ("butterfly (recursive doubling)", 4, 4, 4, 8),
    ("ring all-reduce", 2 * (P - 1), 2 * (P - 1), 2 * (P - 1) / P, 4 * (P - 1) / P),
)


def shape_ms(shape, rows, rtt_us, nic_gb_s, step_sw_us):
    _, latencies, lanes, nic_volume, cpu_volume = shape
    steps = {2: 1, 1: 1, 4: 4, 30: 30}[latencies]  # software steps
    bytes_us = max(nic_volume * V_KB * rows / nic_gb_s, cpu_volume * V_KB * rows / CPU_GB_S)  # KB over GB/s is microseconds
    per_layer_us = latencies * rtt_us / 2.0 + steps * step_sw_us + lanes * 5.5 + bytes_us
    return 52 * per_layer_us / 1000.0

def shape_total_ms(shape, rows, rtt_us, nic_gb_s, step_sw_us):
    return shape_ms(shape, rows, rtt_us, nic_gb_s, step_sw_us) + PEER_MS + owner_ms(rows)


NETWORKS = (
    ("cloud ring (60 us, 2.2 GB/s)", 60.0, 2.2),
    ("wired 10 GbE (200 us)", 200.0, 1.1),
    ("wired 2.5 GbE (200 us)", 200.0, 0.28),
    ("wired 1 GbE (200 us)", 200.0, 0.11),
    ("WiFi (3,000 us, 1 GbE class)", 3000.0, 0.11),
)
for step_sw in (29.0, 100.0):
    print("\nShapes of the exchange, tokens a second for 1 row / 6 rows with 3.5 accepted; software %d us a step (derived; networks assumed):" % step_sw)
    print("%-30s" % "network" + "".join("%-26s" % s[0][:24] for s in SHAPES))
    worst = {s[0]: 1.0 for s in SHAPES}
    for name, rtt, nic in NETWORKS:
        cells, best1, best6 = [], 0.0, 0.0
        vals = [(1000.0 / shape_total_ms(s, 1, rtt, nic, step_sw), 3.5 / shape_total_ms(s, 6, rtt, nic, step_sw) * 1000.0) for s in SHAPES]
        best1, best6 = max(v[0] for v in vals), max(v[1] for v in vals)
        for s, (a, b) in zip(SHAPES, vals):
            cells.append("%5.1f / %5.1f           " % (a, b))
            worst[s[0]] = min(worst[s[0]], a / best1, b / best6)
        print("%-30s" % name + "".join(cells))
    print("%-30s" % "worst share of the best" + "".join("%-26s" % ("%.0f%%" % (100 * worst[s[0]])) for s in SHAPES))

# ---- The software of an ordinary PC, MEASURED (PERF-180 and PERF-181, docs/benchmarks/sync-shapes-loopback-results.txt and tls-suites-and-spin-results.txt): sync-bench on the loopback of an i7-1355U under Windows 11, 4 and 8 nodes, one token of 8 KB, no wire.
# THREE runs of the same test, in three machine states (another program of the owner's running in the background in the first two, idle in the third), differ by up to 2.9x in absolute time (the ratios between the shapes held less well: the butterfly 0.58 to 1.08 of the star), so every figure is a RANGE; the QUIET column is the third run (machine at 8 to 30 percent, the WSL virtual machine idle), the nearest to a dedicated node.
# a lane the hub serves 70 to 210 us (quiet 72: time of the star over n - 1), a step of the butterfly 90 to 285 (quiet 125), each other node of an all-to-all 90 to 275 (quiet 110). TLS 1.3 adds, per 8 KB message, 16 us with AES-256-GCM and 13.5 with AES-128-GCM (quiet, median of 3: the +38 of the first measurement was noise).
# 16 nodes cannot run on 12 logical CPUs, so the 16-node figures EXTRAPOLATE these.
WIN_LANE_US, WIN_STEP_US, WIN_PEER_US = (70.0, 210.0), (90.0, 285.0), (90.0, 275.0)
WIN_QUIET = {"lane": 72.0, "step": 125.0, "peer": 110.0}
TLS_US = 16.0
print("\nOne row on the software of an ordinary Windows PC (measured at 4 and 8 nodes in three runs, extrapolated to 16; no wire, no network); tokens a second with the owner's 11.7 ms and the session peer's 4:")
print("%-20s %8s | %16s %16s | %22s" % ("shape", "messages", "quiet, no TLS", "quiet, TLS", "all three runs, no TLS"))
for name, units, per, quiet in (
    ("star through a hub", WIN_LANE_US, 15, WIN_QUIET["lane"]),
    ("all-to-all", WIN_PEER_US, 15, WIN_QUIET["peer"]),
    ("butterfly", WIN_STEP_US, 4, WIN_QUIET["step"]),
):
    def rate(unit, tls=0.0):
        return 1000.0 / (52 * per * (unit + tls) / 1000.0 + PEER_MS + owner_ms(1))
    print("%-20s %8d | %9.1f ms %4.1f | %9.1f ms %4.1f | %10.1f to %.1f" % (
        name, per,
        52 * per * quiet / 1000.0, rate(quiet),
        52 * per * (quiet + TLS_US) / 1000.0, rate(quiet, TLS_US),
        rate(units[1]), rate(units[0])))

# ---- Guesses (rows of a pass) on the quiet Windows constants (PERF-182). A pass of R rows carries the model's own token and R - 1 guesses; with a per-position acceptance p it accepts A = (1 - p^R) / (1 - p) tokens (3.5 of 6 rows is p = 0.78, 'code that repeats').
# Per extra row, per message, MEASURED quiet at 4 and 8 nodes (tokens 1, 3, 5 of the third run; one token = 8 KB): a star lane 32 us, an all-to-all peer 50, a butterfly step 50; TLS adds 7.4 us a message for each further row (5 tokens against 1). Nemotron's vector (2,688 values of 4 bytes) is 1.31 times the bench's (2,048): the per-row terms are scaled by that.
# The owner: 11.7 ms for one row, 37.8 for six (emulator, S5), linear between and beyond six (the experts' union saturates, so beyond six this is pessimistic). NOT counted: the cost of the draft itself (free for a lookup draft on repeating text; the 0.6B model draft of PERF-159 costs about 11 ms a drafted token and would eat the gain), the router of every PC in a butterfly, the extra reading of attention for the guesses.
ROW_UNIT_US = {"star": 32.0, "a2a": 50.0, "butterfly": 50.0}
UNIT_US = {"star": (15, 72.0), "a2a": (15, 110.0), "butterfly": (4, 125.0)}
NEMOTRON_VS_BENCH = 2688 / 2048
TLS_ROW_US = 7.4


def win_total_ms(shape, rows, tls):
    per, unit = UNIT_US[shape]
    row_us = ROW_UNIT_US[shape] * NEMOTRON_VS_BENCH
    tls_us = (16.0 + TLS_ROW_US * NEMOTRON_VS_BENCH * (rows - 1)) if tls else 0.0
    layer = per * (unit + row_us * (rows - 1) + tls_us)
    owner = OWNER_1 + (OWNER_6 - OWNER_1) * (rows - 1) / 5.0
    return 52 * layer / 1000.0 + PEER_MS + owner


def accepted(rows, p):
    return float(rows) if p >= 1.0 else (1 - p**rows) / (1 - p)


print("\nGuesses on the quiet Windows constants (one pass of R rows, R = 1 to 8; tokens a second = accepted tokens / pass time; the draft is free; PC software only, no wire):")
for tls in (False, True):
    print("\n  %s" % ("with TLS (AES-256-GCM)" if tls else "without TLS"))
    print("  %-20s %-22s %s" % ("shape", "p (acceptance)", "best R: tokens a second   | at R = 1 / 2 / 4 / 6 / 8"))
    for shape in ("star", "a2a", "butterfly"):
        for p, label in ((0.60, "0.60 (ordinary text?)"), (0.78, "0.78 (repeating code)"), (0.90, "0.90 (near verbatim)")):
            rates = {r: accepted(r, p) / win_total_ms(shape, r, tls) * 1000.0 for r in range(1, 9)}
            best = max(rates, key=rates.get)
            print("  %-20s %-22s R=%d: %5.1f             | %s" % (shape, label, best, rates[best], " / ".join("%.1f" % rates[r] for r in (1, 2, 4, 6, 8))))
need = {}
for shape in ("star", "a2a", "butterfly"):
    for tls in (False, True):
        ok = [r for r in range(1, 9) if 70.0 * win_total_ms(shape, r, tls) / 1000.0 <= r]
        need[(shape, tls)] = min((70.0 * win_total_ms(shape, r, tls) / 1000.0 / r) for r in range(1, 9))
print("\n  Share of its rows a pass must accept for 70 tokens a second at the best R (A / R; above 1 it cannot):")
for shape in ("star", "a2a", "butterfly"):
    print("    %-10s without TLS %.2f, with TLS %.2f" % (shape, need[(shape, False)], need[(shape, True)]))
# Ceiling with perfect guesses (every guess accepted, A = R) and the lever on the bytes of a row: a wire format of 2 bytes a value instead of 4 halves the per-row terms (it changes the sums' precision: the owner's call, not applied above).
def win_total_ms_bytes(shape, rows, tls, row_scale):
    global NEMOTRON_VS_BENCH
    saved = NEMOTRON_VS_BENCH
    NEMOTRON_VS_BENCH = saved * row_scale
    try:
        return win_total_ms(shape, rows, tls)
    finally:
        NEMOTRON_VS_BENCH = saved


print("\n  Ceiling with perfect guesses (A = R), best R of 1 to 8, tokens a second; and with a 2-byte wire format (per-row terms halved), at p = 0.78 and with perfect guesses:")
print("  %-10s %-12s %-22s %-26s %-26s" % ("shape", "TLS", "perfect guesses", "2-byte wire, p = 0.78", "2-byte wire, perfect"))
for shape in ("star", "a2a", "butterfly"):
    for tls in (False, True):
        perfect = max((r / win_total_ms(shape, r, tls) * 1000.0, r) for r in range(1, 9))
        half78 = max((accepted(r, 0.78) / win_total_ms_bytes(shape, r, tls, 0.5) * 1000.0, r) for r in range(1, 9))
        halfp = max((r / win_total_ms_bytes(shape, r, tls, 0.5) * 1000.0, r) for r in range(1, 9))
        print("  %-10s %-12s %5.1f at R=%d          %5.1f at R=%d              %5.1f at R=%d" % (shape, "TLS" if tls else "no TLS", perfect[0], perfect[1], half78[0], half78[1], halfp[0], halfp[1]))

# ---- All the levers stacked, one user (PERF-183: the owner's order, first 70 for a single user, then many users). Each lever is labelled MEASURED (quiet Windows loopback, PERF-181 and PERF-183), DERIVED, or ASSUMED.
# Butterfly exchange on 16 PCs, owner as S5, session peer 4 ms, TLS on. A pass of R rows (R = 1 to 8) accepts A = (1 - p^R) / (1 - p) tokens.
#   path    = (microseconds of one butterfly step for one row, microseconds for each further row, before the 1.31 of Nemotron's vector):
#             the bench's own path with a reader thread (125, 50: MEASURED, third quiet run); the LEAN path measured in PERF-183 (95, 40: a butterfly written with one blocking read per step on the node's own thread, no reader thread, no header, no zero fill;
#             4 nodes 186 to 221 us for one token = 93 to 110 a step, 33 to 66 a further row a step; two runs, the machine at 7 to 22 percent; in the same session it was 1.4 to 2.4 times faster than the threaded butterfly, whose absolute time swung 1.7 times between sessions);
#             a HOPED path (70, 25: ASSUMED, no measurement supports it: a raw echo is 63 us a round trip and 14.5 a further 8 KB a message)
#   overlap = two half-batches, so that one half exchanges while the other computes: saves up to half of the owner's time, never more than half of the exchange (DERIVED; needs R >= 2; ASSUMED perfect)
#   wire2   = 2 bytes a value instead of 4: the per-row terms halve (changes the precision of the sums: the owner's call)
#   aes128  = AES-128-GCM 13.5 us + 7.4 a further row a message, instead of AES-256-GCM 16 (MEASURED; a security choice of the owner's)
PATH_THREADED, PATH_LEAN, PATH_HOPED = (125.0, 50.0), (95.0, 40.0), (70.0, 25.0)


# PERF-186 (UDP datagrams on the loopback, this PC, two runs): a swap of two nodes 16 to 18 us (TCP 40 to 42), a step of a 4- or 8-node butterfly 40 to 55 us (TCP about 100), each further 8 KB row 2 to 20 us a step (TCP 40 to 100; taken 10 for UDP).
# MEASURED on the loopback only: no wire, no fragmentation, loss only simulated. The reliable protocol and the authenticated encryption are now BUILT (PERF-188, apps/mesh-peer/src/udp_link.rs, udp-link-results.txt) and the link costs about the same as the raw UDP exchange in the same machine state (+3 us a step at 2 nodes, +-0 at 4 and 8: the non-blocking poll saves what the AEAD costs), so TLS_UDP (about 8 us for the AEAD of a datagram, 2 us a further row) is a safe figure, not a measured one; the values are unchanged.
PATH_UDP, TLS_UDP = (45.0, 10.0), (8.0, 2.0)
# PERF-186 (engine kernels against the memory): the BF16 projection reads 40 to 46 GB/s at 2 to 4 threads, the squared-ReLU expert only 16 to 18 at any thread count. ASSUMED: the experts are half of the owner's time and their kernel can be brought to the projection's rate (2.7 times):
# the owner's time times 0.5 + 0.5 / 2.7 = 0.685.
OWNER_FASTER = 0.685
# PERF-187 (the expert kernel rebuilt, exact): MEASURED at 2 to 4 threads the up projection alone reads 1.7 to 2.0 times faster than before (30 to 33 GB/s against 16 to 18) and the dense expert 1.6 to 1.85 times (26 to 31 against 16 to 18);
# with the experts half of the owner's time made 1.8 times faster: 0.5 + 0.5 / 1.8 = 0.78. At one thread the gain is 1.2 to 1.5 times (20 to 27 GB/s against 17 to 18), which would be 0.88 to 0.92.
OWNER_MEASURED = 0.78


def stacked_pass_ms(rows, path, overlap, wire2, aes128, tls=None, owner_scale=1.0):
    """Milliseconds of one pass of `rows` rows on the stack (PERF-185 reuses it for real drafts: the time of a pass of R rows)."""
    fixed, row_us = path
    per_row = row_us * NEMOTRON_VS_BENCH * (0.5 if wire2 else 1.0)
    tls0, tls_row = tls if tls is not None else ((13.5, 7.4) if aes128 else (16.0, 7.4))
    step = fixed + per_row * (rows - 1) + tls0 + tls_row * NEMOTRON_VS_BENCH * (rows - 1) * (0.5 if wire2 else 1.0)
    exchange_ms = 52 * 4 * step / 1000.0
    owner = (OWNER_1 + (OWNER_6 - OWNER_1) * (rows - 1) / 5.0) * owner_scale
    saved = min(owner * 0.5, exchange_ms * 0.5) if (overlap and rows >= 2) else 0.0
    return exchange_ms + owner - saved + PEER_MS


def stacked_tokens_a_second(p, path, overlap, wire2, aes128, max_rows=8):
    best = (0.0, 0)
    for rows in range(1, max_rows + 1):
        total = stacked_pass_ms(rows, path, overlap, wire2, aes128)
        rate = accepted(rows, p) / total * 1000.0
        best = max(best, (rate, rows))
    return best


print("\nAll the levers stacked, one user, 16 PCs, butterfly, tokens a second at the best R of 1 to 8 (the draft is a free lookup; no wire; PC software only):")
steps = (
    ("bench path (reader thread), AES-256", dict(path=PATH_THREADED, overlap=False, wire2=False, aes128=False)),
    ("+ AES-128-GCM", dict(path=PATH_THREADED, overlap=False, wire2=False, aes128=True)),
    ("+ LEAN path (measured 95 + 40/row)", dict(path=PATH_LEAN, overlap=False, wire2=False, aes128=True)),
    ("+ compute/exchange overlap (R >= 2)", dict(path=PATH_LEAN, overlap=True, wire2=False, aes128=True)),
    ("+ 2-byte wire (the owner's call)", dict(path=PATH_LEAN, overlap=True, wire2=True, aes128=True)),
    ("same with the HOPED path (70 + 25/row)", dict(path=PATH_HOPED, overlap=True, wire2=True, aes128=True)),
)
print("%-42s %s" % ("stack", "p = 0.78            p = 0.90            p = 0.95            perfect"))
for name, kw in steps:
    cells = []
    for p in (0.78, 0.90, 0.95, 1.0):
        rate, rows = stacked_tokens_a_second(p, **kw)
        cells.append("%5.1f (R=%d)       " % (rate, rows))
    print("%-42s %s" % (name, "".join(cells)))
print("\nSmallest per-position acceptance p that gives 70 tokens a second, by stack (None: not even with perfect guesses):")
for name, kw in steps:
    need = None
    for k in range(0, 1001):
        p = k / 1000.0
        if stacked_tokens_a_second(p, **kw)[0] >= 70.0:
            need = p
            break
    print("  %-42s %s" % (name, "%.3f" % need if need is not None else "None"))