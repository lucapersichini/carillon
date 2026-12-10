"""PERF-202: what a cheaper extra row would give the ring (DERIVED, loopback, optimistic end, no network). The owner's compute is 10.7 ms at one row and about 6.7 ms more for every extra row (measured, row-cost-results.txt); a pass of R rows
costs owner(R) + 208 steps of (46 + 8 (R - 1)) us + the session peer (4 ms) + 10 percent of the owner's wait, and accepts (1 - p^R) / (1 - p) tokens for a free draft of per-position acceptance p. Prints the best tokens a second over R."""
PEER = 4.0


def pass_ms(rows, owner1, owner6, s1, s_row, wait_share):
    owner = owner1 + (owner6 - owner1) * (rows - 1) / 5.0
    return owner + 52 * 4 * (s1 + s_row * (rows - 1)) / 1000.0 + PEER + wait_share * owner


def acc(r, p):
    return float(r) if p >= 1 else (1 - p**r) / (1 - p)


def best(p, kw, maxr=12):
    return max((acc(r, p) / pass_ms(r, **kw) * 1000.0, r) for r in range(1, maxr + 1))


def mk(o1, per_row):
    return dict(owner1=o1, owner6=o1 + 5 * per_row, s1=46.0, s_row=8.0, wait_share=0.1)


cases = [
    ("measured now (sliced base): 10.7 ms + 6.7 ms a row", mk(10.7, 6.7)),
    ("rows 2x cheaper (3.3 ms a row)", mk(10.7, 3.3)),
    ("rows 4x cheaper (1.7 ms a row)", mk(10.7, 1.7)),
    ("quantized experts, 1 row 8.3 ms, rows 3.3 ms", mk(8.3, 3.3)),
    ("quantized all, 1 row 6.0 ms, rows 1.7 ms", mk(6.0, 1.7)),
]
print("%-52s %s" % ("loopback optimistic; free draft of per-position acceptance p", "  p=0.67        p=0.78        p=0.90        p=0.95"))
for name, kw in cases:
    print("%-52s %s" % (name, "  ".join("%5.1f (R=%2d)" % best(p, kw) for p in (0.67, 0.78, 0.90, 0.95))))
print()
print("accepted tokens a pass the drafts must give for 70 tokens a second, at R rows, now:        ", [(r, round(70 * pass_ms(r, **cases[0][1]) / 1000.0, 2)) for r in (1, 2, 3, 4, 6, 8)])
print("the same with rows 4x cheaper:                                                           ", [(r, round(70 * pass_ms(r, **cases[2][1]) / 1000.0, 2)) for r in (1, 2, 3, 4, 6, 8)])
