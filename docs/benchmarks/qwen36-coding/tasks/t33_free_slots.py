ID = "t33-free-slots"
TIER = 4
ENTRY = ["merge_busy", "free_slots", "first_free", "busy_minutes"]

BUGGY = '''
def merge_busy(busy):
    """Merges busy intervals. `busy` is a list of (start, end) pairs of minutes with start < end,
    in any order, possibly overlapping. Intervals that overlap or touch (one ends exactly where
    the other starts) become one. Returns a new list of (start, end) tuples sorted by start,
    none overlapping or touching another."""
    if not busy:
        return []
    ordered = sorted(busy, key=lambda interval: interval[1])
    merged = [list(ordered[0])]
    for start, end in ordered[1:]:
        last = merged[-1]
        if start < last[1]:
            last[1] = max(last[1], end)
        else:
            merged.append([start, end])
    return [tuple(interval) for interval in merged]


def free_slots(busy, day_start, day_end, min_length=1):
    """The free intervals of the day [day_start, day_end): the maximal (start, end) tuples, in
    order, not covered by any busy interval and at least `min_length` minutes long. Busy time
    outside the day is ignored."""
    slots = []
    cursor = day_start
    for start, end in merge_busy(busy):
        if end <= day_start or start >= day_end:
            continue
        if start - cursor >= min_length:
            slots.append((cursor, start))
        cursor = max(cursor, end)
    if day_end - cursor >= min_length:
        slots.append((cursor, day_end))
    return slots


def first_free(busy, day_start, day_end, length):
    """Start of the earliest free interval of at least `length` minutes, or None."""
    slots = free_slots(busy, day_start, day_end, length)
    return slots[0][0] if slots else None


def busy_minutes(busy, day_start, day_end):
    """Total minutes of the day [day_start, day_end) covered by at least one busy interval."""
    total = 0
    for start, end in merge_busy(busy):
        total += max(0, min(end, day_end) - max(start, day_start))
    return total
'''

REPORT = ("My calendar has a workshop from 9:00 to 11:00 and a call from 9:30 to 10:00 inside it; free_slots "
          "says I am free from 8:00 until 9:30, which is wrong. Also merge_busy keeps two back-to-back "
          "meetings (10:00-11:00 and 11:00-12:00) as two separate entries.")

PROMPT = ("This Python module has a bug report against it.\n\n```python\n" + BUGGY.strip("\n") + "\n```\n\n"
          "Report from a user: " + REPORT + "\n\n"
          "Find and fix the bug(s). Reply with the complete corrected module in one Python code block, "
          "keeping every name and signature.")


def _edit(source, *changes):
    for old, new in changes:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    return source


SORT = ("key=lambda interval: interval[1])", "key=lambda interval: interval[0])")
TOUCH = ("if start < last[1]:", "if start <= last[1]:")

REFERENCE = _edit(BUGGY, SORT, TOUCH)

MUTANTS = [
    BUGGY,
    # only the sort key fixed: touching meetings stay apart
    _edit(BUGGY, SORT),
    # only the touching case fixed: still sorted by end
    _edit(BUGGY, TOUCH),
    # touching read as "one minute apart": merges meetings with a real gap
    _edit(BUGGY, SORT, ("if start < last[1]:", "if start <= last[1] + 1:")),
]


def check(ns):
    mb, fs, ff, bm = ns["merge_busy"], ns["free_slots"], ns["first_free"], ns["busy_minutes"]
    assert mb([]) == []
    assert mb([(540, 660), (570, 600)]) == [(540, 660)], "an interval inside another"
    assert mb([(600, 660), (660, 720)]) == [(600, 720)], "touching intervals must merge"
    assert mb([(600, 660), (661, 720)]) == [(600, 660), (661, 720)]
    assert mb([(700, 760), (480, 500), (490, 530), (530, 540), (800, 810), (750, 755)]) == \
        [(480, 540), (700, 760), (800, 810)]
    assert mb([(10, 20)]) == [(10, 20)]
    assert fs([(540, 660), (570, 600)], 480, 1020) == [(480, 540), (660, 1020)], "free time inside a meeting"
    assert fs([], 480, 540) == [(480, 540)]
    assert fs([(400, 1100)], 480, 1020) == []
    assert fs([(420, 500), (1000, 1100)], 480, 1020) == [(500, 1000)]
    assert fs([(500, 505), (510, 600)], 480, 620, 10) == [(480, 500), (600, 620)]
    assert fs([(600, 660), (660, 720), (300, 400), (1100, 1200)], 480, 780) == [(480, 600), (720, 780)]
    assert fs([(600, 660), (661, 720)], 480, 780) == [(480, 600), (660, 661), (720, 780)]
    assert ff([(540, 660), (570, 600)], 480, 1020, 60) == 480
    assert ff([(540, 660), (570, 600)], 480, 1020, 61) == 660
    assert ff([(480, 1020)], 480, 1020, 1) is None
    assert bm([(540, 660), (570, 600), (1000, 1100)], 480, 1020) == 140
    assert bm([(600, 660), (660, 720), (650, 700)], 0, 1440) == 120
    assert bm([], 0, 10) == 0
