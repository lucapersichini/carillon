"""16 PCs, butterfly, one user, loopback (no wire): tokens a second from the pieces as MEASURED by PERF-187 to PERF-192, against the inputs of the earlier derivation (ADR 0101, hybrid-70-budget.py). All DERIVED.
Usage: python -I hybrid-70-budget-measured.py (the output is in hybrid-70-budget-measured-results.txt). Prints only; reads nothing.

A pass of R rows costs  owner(R) + 52 * 4 * step(R) + peer + wait  and accepts A = (1 - p^R) / (1 - p) tokens (p = the per-position acceptance of the draft, the draft itself free).
Inputs
  earlier derivation (reproduces its 24.1 ms / 41.4 tokens a second):  owner 11.7 / 37.8 ms (1 / 6 rows, the emulator) x 0.78 (the expert kernel of PERF-187 on half of it), a step of 45 + 8 us and 12 us a further row (x 1.31 for Nemotron's vector), no wait.
  measured, optimistic / pessimistic ends:  owner alone at 2 + 2 threads 17-19 ms (1 row) and 54-56 (6 rows), linear between (PERF-191); a butterfly step with the node's thread on a fast core 48-62 us for one row
    (PERF-192: 'floor', at 2 nodes, over the encrypted UDP link) and 20-29 us a further row (PERF-191: 6 rows against 1 at 2 nodes); the wait for the slowest node 10 to 50 percent of the owner's time (ASSUMED: 2-10 ms at one row, from a skew of
    42-191 us a layer at 4 nodes on one PC); the session peer 4 ms as before (not remeasured).
  before the work:  one thread (owner 25 / 80 ms), the threaded TCP bench path 125 us + 16 us of TLS a step, 57 us a further row, a wait of 30 percent.
  overlap = two half-batches, saves up to half of the owner's time, never more than half of the exchange (ASSUMED perfect; not built; needs rows >= 2 and a free core). 2-byte wire = per-row terms halved (the owner's call; not applied elsewhere).
NOT in it: the network (wire time, latency, loss, jitter: nothing measured), 16 PCs (the wait is a guess), the real weights, the draft's own cost, heterogeneous or busy PCs.
"""
PEER = 4.0  # the session peer's ms, unchanged from the earlier derivation


def accepted(rows, p):
    return float(rows) if p >= 1.0 else (1 - p**rows) / (1 - p)


def pass_ms(rows, owner1, owner6, s1, s_row, wait_share, overlap=False, wire2=False):
    owner = owner1 + (owner6 - owner1) * (rows - 1) / 5.0
    step_us = s1 + s_row * (0.5 if wire2 else 1.0) * (rows - 1)
    exch = 52 * 4 * step_us / 1000.0
    wait = wait_share * owner
    saved = min(owner * 0.5, exch * 0.5) if (overlap and rows >= 2) else 0.0
    return owner + exch + PEER + wait - saved


def best(p, **kw):
    return max((accepted(r, p) / pass_ms(r, **kw) * 1000.0, r) for r in range(1, 9))


OLD = dict(owner1=11.7 * 0.78, owner6=37.8 * 0.78, s1=45.0 + 8.0, s_row=(10.0 + 2.0) * 2688 / 2048, wait_share=0.0)
NEW_LOW = dict(owner1=17.0, owner6=54.0, s1=48.0, s_row=20.0, wait_share=0.1)
NEW_HIGH = dict(owner1=19.0, owner6=56.0, s1=62.0, s_row=29.0, wait_share=0.5)
BEFORE = dict(owner1=25.0, owner6=80.0, s1=125.0 + 16.0, s_row=(50.0 + 7.4) * 2688 / 2048, wait_share=0.3)

print("pass of ONE row, ms, and tokens a second without a draft")
for name, kw in (("earlier derivation (owner 9.1 ms, UDP 53 us a step, no wait)", OLD), ("measured, optimistic ends", NEW_LOW), ("measured, pessimistic ends", NEW_HIGH), ("before the work (1 thread, TCP bench path 141 us a step)", BEFORE)):
    t = pass_ms(1, **kw)
    print("  %-62s %6.1f ms  %5.1f tok/s" % (name, t, 1000.0 / t))

for label, flags in (("exact (no overlap, 4-byte wire)", dict()), ("+ overlap of compute and exchange (assumed perfect, needs a free core)", dict(overlap=True)), ("+ overlap + 2-byte wire (the owner's call; per-row terms halved)", dict(overlap=True, wire2=True))):
    print("\n%s: best tokens a second (rows of the pass) by per-position acceptance p" % label)
    print("  %-12s %-22s %-22s %-22s" % ("p", "earlier derivation", "measured optimistic", "measured pessimistic"))
    for p in (0.78, 0.90, 0.95, 1.0):
        cells = []
        for kw in (OLD, NEW_LOW, NEW_HIGH):
            rate, rows = best(p, **kw, **flags)
            cells.append("%5.1f (R=%d)         " % (rate, rows))
        print("  %-12s %s" % (p, "".join(cells)))

print("\nsmallest p that reaches 70 tokens a second (None: not even with perfect guesses)")
for label, flags in (("exact", dict()), ("+ overlap", dict(overlap=True)), ("+ overlap + 2-byte wire", dict(overlap=True, wire2=True))):
    out = []
    for name, kw in (("earlier", OLD), ("optimistic", NEW_LOW), ("pessimistic", NEW_HIGH)):
        need = next((k / 1000.0 for k in range(0, 1001) if best(k / 1000.0, **kw, **flags)[0] >= 70.0), None)
        out.append("%s %s" % (name, "%.3f" % need if need is not None else "None"))
    print("  %-26s %s" % (label, " | ".join(out)))
