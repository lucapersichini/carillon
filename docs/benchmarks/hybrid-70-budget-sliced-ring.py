"""PERF-201: the same as hybrid-70-budget-sliced.py (PERF-200) with the saving MEASURED IN THE RING instead of the kernel microbench's: owner compute -4.7 ms at one row and -2.2 at six (owner1 15.7 / 17.6 -> 11.0 / 12.9, owner6 53 / 60.5 -> 50.8 / 58.3; ring-sliced-results.txt, owner alone with a 220 us wait, medians of 5 interleaved runs). Still DERIVED for 16 PCs on the loopback: no network, no real PCs.
Below, the original text of hybrid-70-budget-base.py: Tokens a second of the ring WITH THE BASE (PERF-198), derived from the pieces measured on this PC, for 16 PCs, the butterfly, one user, loopback (no wire). Prints only.
A pass of R rows costs  owner(R) + 52 * 4 * step(R) + peer + wait,  no overlap (not in the base), the 2-byte wire (in the base, so the per-row term of a step is the FP16 one).
Pieces (ring-base-results.txt and PERF-191/192/194/197): owner 1 row = the base's compute (read-ahead included) 15.7 ms standalone, 17.6 median of a loaded batch; owner 6 rows 53 / 60.5; step of one row 46 / 66 us (2-node floor with placement,
FP16, read-ahead), per extra row 8 / 14 us (FP16 floors at 6 rows against 1); wait for the slowest PC 10 / 50 percent of the owner (PERF-191's skew); the session peer 4 ms (unchanged from the earlier derivation).
Usage: python hybrid-70-budget-base.py   (then, for the real drafts of PERF-185: python hybrid-70-budget-base.py draft-simulation-drafts.json hybrid-70-budget.py)"""
import contextlib
import io
import sys

PEER = 4.0
OPT = dict(owner1=11.0, owner6=50.8, s1=46.0, s_row=8.0, wait_share=0.1)
PES = dict(owner1=12.9, owner6=58.3, s1=66.0, s_row=14.0, wait_share=0.5)
BEFORE = dict(owner1=15.7, owner6=53.0, s1=46.0, s_row=8.0, wait_share=0.1)  # the last derivation's optimistic end (4-byte wire, no read-ahead, no placement)
BEFORE_P = dict(owner1=17.6, owner6=60.5, s1=66.0, s_row=14.0, wait_share=0.5)  # its pessimistic end


def pass_ms(rows, owner1, owner6, s1, s_row, wait_share):
    owner = owner1 + (owner6 - owner1) * (rows - 1) / 5.0
    return owner + 52 * 4 * (s1 + s_row * (rows - 1)) / 1000.0 + PEER + wait_share * owner


def accepted(rows, p):
    return float(rows) if p >= 1.0 else (1 - p**rows) / (1 - p)


def best(p, kw):
    return max((accepted(r, p) / pass_ms(r, **kw) * 1000.0, r) for r in range(1, 9))


if len(sys.argv) == 1:
    print("a pass of ONE row and tokens a second without a draft")
    for name, kw in (("PERF-199 base, optimistic end", BEFORE), ("with sliced experts, optimistic end", OPT), ("PERF-199 base, pessimistic end", BEFORE_P), ("with sliced experts, pessimistic end", PES)):
        t = pass_ms(1, **kw)
        print("  %-48s %5.1f ms  %5.1f tok/s" % (name, t, 1000.0 / t))
    print("\nbest tokens a second (rows of the pass) by per-position acceptance p of a free draft")
    print("  %-6s %-24s %-24s %-24s %-24s" % ("p", "sliced optimistic", "sliced pessimistic", "PERF-199 optimistic", "PERF-199 pessimistic"))
    for p in (0.67, 0.78, 0.90, 0.95, 1.0):
        print("  %-6s %s" % (p, "".join("%5.1f (R=%d)             " % best(p, kw) for kw in (OPT, PES, BEFORE, BEFORE_P))))
    print("\nsmallest p that reaches 70 (None: not even with perfect guesses)")
    for name, kw in (("sliced optimistic", OPT), ("sliced pessimistic", PES), ("PERF-199 optimistic", BEFORE), ("PERF-199 pessimistic", BEFORE_P)):
        need = next((k / 1000.0 for k in range(0, 1001) if best(k / 1000.0, kw)[0] >= 70.0), None)
        print("  %-20s %s" % (name, "%.3f" % need if need is not None else "None"))
else:
    # the real drafts of PERF-185 replayed on these costs: draft-simulate.py with its stacks replaced by the two ends (and the last derivation's)
    src = open("draft-simulate.py", encoding="utf-8").read()
    a = src.index("STACKS = {")
    b = src.index("BUCKETS = [")
    mine = (
        'STACKS = {"sliced optimistic": None, "sliced pessimistic": None, "PERF-199 optimistic": None, "PERF-199 pessimistic": None}\n'
        "MAX_DRAFT = 7\n"
        "_KW = {'sliced optimistic': OPT, 'sliced pessimistic': PES, 'PERF-199 optimistic': BEFORE, 'PERF-199 pessimistic': BEFORE_P}\n"
        "PASS_MS = {name: [None] + [pass_ms(r, **_KW[name]) for r in range(1, MAX_DRAFT + 2)] for name in STACKS}\n"
    )
    exec(compile(src[:a] + mine + src[b:], "draft-simulate", "exec"), dict(globals(), __name__="__main__"))
