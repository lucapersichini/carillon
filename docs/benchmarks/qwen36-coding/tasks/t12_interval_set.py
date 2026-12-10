ID = "t12-interval-set"
TIER = 2
ENTRY = ["IntervalSet"]
PROMPT = """Write a Python class `IntervalSet` that holds a set of integers as sorted, disjoint half-open intervals [start, end) (start included, end excluded).

- `IntervalSet()` creates an empty set.
- `add(start: int, end: int) -> None` adds every integer x with start <= x < end. Intervals that overlap or touch are merged: after add(1, 3) and add(3, 5) the set holds the single interval (1, 5).
- `remove(start: int, end: int) -> None` removes every integer x with start <= x < end; this may split an interval in two (removing [3, 5) from (1, 8) leaves (1, 3) and (5, 8)).
- `gaps(start: int, end: int) -> list[tuple[int, int]]` returns the maximal intervals inside [start, end) that the set does NOT hold, as (start, end) tuples sorted by start; it does not change the set.
- add, remove and gaps raise ValueError if start > end; start == end is allowed (add and remove then change nothing, gaps returns []).
- `x in s` (`__contains__`) is True when some interval holds the integer x; the end of an interval is not held.
- `intervals() -> list[tuple[int, int]]` returns the intervals as (start, end) tuples sorted by start: never an empty interval, never two intervals that overlap or touch.
- `total() -> int` is how many integers the set holds.

Example: after add(1, 3), add(6, 9), add(3, 4): intervals() == [(1, 4), (6, 9)], total() == 6, gaps(0, 10) == [(0, 1), (4, 6), (9, 10)]."""

REFERENCE = '''
class IntervalSet:
    def __init__(self):
        self._iv = []

    @staticmethod
    def _check(start, end):
        if start > end:
            raise ValueError("start > end")

    def add(self, start, end):
        self._check(start, end)
        if start == end:
            return
        out = []
        placed = False
        for s, e in self._iv:
            if e < start:
                out.append((s, e))
            elif s > end:
                if not placed:
                    out.append((start, end))
                    placed = True
                out.append((s, e))
            else:
                start, end = min(s, start), max(e, end)
        if not placed:
            out.append((start, end))
        self._iv = out

    def remove(self, start, end):
        self._check(start, end)
        if start == end:
            return
        out = []
        for s, e in self._iv:
            if e <= start or s >= end:
                out.append((s, e))
            else:
                if s < start:
                    out.append((s, start))
                if e > end:
                    out.append((end, e))
        self._iv = out

    def gaps(self, start, end):
        self._check(start, end)
        out = []
        cur = start
        for s, e in self._iv:
            if e <= cur:
                continue
            if s >= end:
                break
            if s > cur:
                out.append((cur, s))
            cur = max(cur, e)
        if cur < end:
            out.append((cur, end))
        return out

    def __contains__(self, x):
        return any(s <= x < e for s, e in self._iv)

    def intervals(self):
        return list(self._iv)

    def total(self):
        return sum(e - s for s, e in self._iv)
'''

MUTANTS = [
    # touching intervals are not merged
    REFERENCE.replace("if e < start:", "if e <= start:").replace("elif s > end:", "elif s >= end:"),
    # remove keeps only the left part of a split interval
    REFERENCE.replace('''                if s < start:
                    out.append((s, start))
                if e > end:
                    out.append((end, e))''', '''                if s < start:
                    out.append((s, start))
                elif e > end:
                    out.append((end, e))'''),
    # the end of an interval counts as held
    REFERENCE.replace("any(s <= x < e for", "any(s <= x <= e for"),
    # gaps forgets the gap after the last interval
    REFERENCE.replace('''        if cur < end:
            out.append((cur, end))
        return out''', '''        if cur < end and not self._iv:
            out.append((cur, end))
        return out'''),
    # start == end raises
    REFERENCE.replace('if start > end:\n            raise', 'if start >= end:\n            raise'),
]


def check(ns):
    import random

    S = ns["IntervalSet"]

    def raises(fn, *args):
        try:
            fn(*args)
        except ValueError:
            return True
        return False

    s = S()
    assert s.intervals() == [] and s.total() == 0 and 0 not in s
    assert s.gaps(0, 5) == [(0, 5)] and s.gaps(3, 3) == []
    s.add(1, 3)
    s.add(6, 9)
    s.add(3, 4)
    assert s.intervals() == [(1, 4), (6, 9)], s.intervals()
    assert s.total() == 6
    assert s.gaps(0, 10) == [(0, 1), (4, 6), (9, 10)]
    assert s.gaps(2, 7) == [(4, 6)]
    assert s.gaps(1, 4) == [] and s.gaps(6, 9) == []
    assert s.gaps(4, 6) == [(4, 6)]
    assert 1 in s and 3 in s and 4 not in s and 0 not in s and 8 in s and 9 not in s
    s.add(4, 6)
    assert s.intervals() == [(1, 9)], "touching on both sides merges"
    s.remove(3, 5)
    assert s.intervals() == [(1, 3), (5, 9)], "remove splits"
    s.remove(0, 2)
    assert s.intervals() == [(2, 3), (5, 9)]
    s.remove(8, 20)
    assert s.intervals() == [(2, 3), (5, 8)]
    s.add(5, 5)
    s.remove(6, 6)
    assert s.intervals() == [(2, 3), (5, 8)], "empty ranges change nothing"
    s.add(-10, 100)
    assert s.intervals() == [(-10, 100)] and s.total() == 110
    s.remove(-10, 100)
    assert s.intervals() == [] and s.total() == 0
    s.add(0, 2)
    s.add(10, 12)
    s.add(5, 6)
    s.add(1, 11)
    assert s.intervals() == [(0, 12)], "one add swallows several intervals"
    for fn in (s.add, s.remove, s.gaps):
        assert raises(fn, 5, 4), "start > end must raise ValueError"
    assert s.intervals() == [(0, 12)]
    assert isinstance(s.intervals(), list) and all(isinstance(t, tuple) for t in s.intervals())
    assert isinstance(s.gaps(-3, 20), list) and all(isinstance(t, tuple) for t in s.gaps(-3, 20))

    # random operations against a set of integers
    rng = random.Random(12)
    for trial in range(60):
        s = S()
        held = set()
        for step in range(25):
            a = rng.randint(-15, 30)
            b = a + rng.randint(0, 12)
            if rng.random() < 0.6:
                s.add(a, b)
                held |= set(range(a, b))
            else:
                s.remove(a, b)
                held -= set(range(a, b))
            runs = []
            for x in sorted(held):
                if runs and runs[-1][1] == x:
                    runs[-1][1] = x + 1
                else:
                    runs.append([x, x + 1])
            assert s.intervals() == [tuple(r) for r in runs], "intervals after step %d" % step
            assert s.total() == len(held)
            for x in range(-17, 44):
                assert (x in s) == (x in held), "contains %d" % x
            g0 = rng.randint(-20, 35)
            g1 = g0 + rng.randint(0, 20)
            free = [x for x in range(g0, g1) if x not in held]
            gruns = []
            for x in free:
                if gruns and gruns[-1][1] == x:
                    gruns[-1][1] = x + 1
                else:
                    gruns.append([x, x + 1])
            assert s.gaps(g0, g1) == [tuple(r) for r in gruns], "gaps(%d, %d)" % (g0, g1)
