"""PERF-206 / PERF-207 / PERF-208: tokens a second of the ring with the INTEGER KERNEL (4-bit codes against an 8-bit input, intmat.rs) on the parts it is built for, DERIVED for 16 PCs from the owner compute MEASURED IN THE RING (ring-int-results.txt, one node with a
220 us wait after each layer, base settings, interleaved batch, medians of 3), exactly as hybrid-70-budget-sliced-ring.py (PERF-201) derives the sliced design: a pass of R rows costs  owner(R) + 52 * 4 * step(R) + peer + wait,  no overlap.

The owner compute of the batch (compute_ms, ms) at 1 and 6 rows:
  base       sliced BF16 experts, 2 expert threads at 1 row, 1 at 6 rows (the better of the two in this batch)   13.5 / 65.9
  routed     the routed slices' up projection on the integer kernel                                              10.9 / 48.1
  rule       routed + shared expert + attention (the parts that fit the quality rule, PERF-206: Granite +0.013 nats)  9.5 / 39.7
  all four   + the Mamba-2 projections at 4 bits (breaks the rule on code: +0.038 nats)                           6.6 / 28.9
  full       routed + shared + attention + the Mamba-2 projections at 6 bits (a byte a code; fits the rule: +0.007 / +0.015 nats)  7.2 / 30.3
             (PERF-207 measured it in a later, slower batch of the same four stacks: all four 7.7 / 34.0 against full 8.4 / 35.7, and the base 17.8 / 80.4; the ratio full / all four, 1.09 and 1.05, is applied here to this batch's all four)
The batch ran about 15 percent slower than a quiet machine (the base alone: 13.5 / 65.9 against 12.7 / 53.8 in the earlier batch of ring-sliced-results.txt); the PESSIMISTIC end here is the batch as it is, the OPTIMISTIC end applies the ratios of PERF-201
(quiet / loaded: 11.0 / 12.9 at one row, 50.8 / 58.3 at six). The step of the ring (46 / 66 us a row of the 2-node floor, 8 / 14 us for each extra row; wait for the slowest PC 10 / 50 percent of the owner; the session peer 4 ms) is
PERF-191 to PERF-199's, loopback; a real network is ASSUMED on top as in net_scenarios.py (one-way latency added per step, the row's 5,376 bytes at the link rate). NOT measured: separate PCs, a real LAN, the real Nemotron weights.
Usage: python hybrid-70-budget-int.py
"""
PEER = 4.0
QUIET = (11.0 / 12.9, 50.8 / 58.3)  # PERF-201's optimistic / pessimistic owner compute at 1 and 6 rows

VARIANTS = {
    "base (BF16 sliced)": (13.5, 65.9),
    "routed slices int": (10.9, 48.1),
    "rule-compatible (routed+shared+attention)": (9.5, 39.7),
    "all four (Mamba-2 at 4 bits too)": (6.6, 28.9),
    "full, inside the rule (Mamba-2 at 6 bits)": (7.2, 30.3),
    # PERF-208: the old base and the NEW BASE in one interleaved batch on a quiet machine (base1: compute_ms medians of 4, 1 and 6 rows: BF16 11.1 / 47.4, integer 6.0 / 25.6) as the optimistic end; the pessimistic end is PERF-201's loaded base
    # (12.9 / 58.3) with this batch's ratio new / old (0.54 at one row, 0.54 at six: 7.0 / 31.5)
    "OLD BASE (BF16 sliced, PERF-208 quiet batch)": (11.1, 47.4, 12.9, 58.3),
    "NEW BASE (integer stack, PERF-208 quiet batch)": (6.0, 25.6, 7.0, 31.5),
}


def ends(owner):
    """(optimistic, pessimistic) owner(1), owner(6) of a variant: measured in the loaded batch (two numbers, the quiet end by PERF-201's ratios) or given for both ends (four numbers)."""
    if len(owner) == 4:
        return (owner[0], owner[1]), (owner[2], owner[3])
    o1, o6 = owner
    return (o1 * QUIET[0], o6 * QUIET[1]), (o1, o6)


def step(extra_us, rate_gbps, pessimistic):
    ser = 5376 * 8 / (rate_gbps * 1000.0)
    s1, s_row = (66.0, 14.0) if pessimistic else (46.0, 8.0)
    return s1 + extra_us + ser, (max(s_row, ser) if rate_gbps < 10 else s_row + ser), (0.5 if pessimistic else 0.1)


def pass_ms(rows, owner, net, pessimistic):
    o1, o6 = ends(owner)[1 if pessimistic else 0]
    s1, s_row, wait = step(*net, pessimistic)
    own = o1 + (o6 - o1) * (rows - 1) / 5.0
    return own + 52 * 4 * (s1 + s_row * (rows - 1)) / 1000.0 + PEER + wait * own


def accepted(rows, p):
    return float(rows) if p >= 1.0 else (1 - p**rows) / (1 - p)


def best(p, owner, net, pessimistic):
    return max((accepted(r, p) / pass_ms(r, owner, net, pessimistic) * 1000.0, r) for r in range(1, 9))


NETS = {
    "loopback (as derived)": (0, 1e9),
    "10 GbE, +50 us a step": (50, 10),
    "1 GbE, +50 us a step": (50, 1),
    "1 GbE, +100 us a step": (100, 1),
}

for net_name, net in NETS.items():
    pess_net = net_name.endswith("+100 us a step")
    print("== network:", net_name)
    for pessimistic in (False, True) if not pess_net else (True,):
        print("  %s end" % ("pessimistic" if pessimistic else "optimistic"))
        print("    %-44s %-18s %-18s %-18s %-18s %-18s" % ("", "one row, no draft", "p 0.67", "p 0.78", "p 0.90", "p 0.95"))
        for name, owner in VARIANTS.items():
            one = 1000.0 / pass_ms(1, owner, net, pessimistic)
            cells = ["%5.1f (R=%d)" % best(p, owner, net, pessimistic) for p in (0.67, 0.78, 0.90, 0.95)]
            print("    %-44s %-18s %-18s %-18s %-18s %-18s" % (name, "%4.1f ms = %4.1f" % (pass_ms(1, owner, net, pessimistic), one), *cells))
    print()
print("smallest per-position acceptance p that reaches 70 tokens a second with a free draft (loopback; None: not even with perfect guesses)")
for pessimistic in (False, True):
    for name, owner in VARIANTS.items():
        need = next((k / 1000.0 for k in range(0, 1001) if best(k / 1000.0, owner, NETS["loopback (as derived)"], pessimistic)[0] >= 70.0), None)
        print("  %-12s %-44s %s" % ("pessimistic" if pessimistic else "optimistic", name, "%.3f" % need if need is not None else "None"))
