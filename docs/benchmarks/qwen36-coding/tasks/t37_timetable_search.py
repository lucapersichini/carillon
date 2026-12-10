ID = "t37-timetable-search"
TIER = 4
ENTRY = ["to_minutes", "to_clock", "first_index", "next_departure", "count_between"]

BUGGY = '''
def to_minutes(clock):
    """"HH:MM" (two digits each, 00:00 to 23:59) -> minutes since midnight; ValueError otherwise."""
    hours, colon, minutes = clock.partition(":")
    if not colon or len(hours) != 2 or len(minutes) != 2 or not (hours + minutes).isdigit():
        raise ValueError("not a time: %r" % clock)
    h, m = int(hours), int(minutes)
    if h > 23 or m > 59:
        raise ValueError("not a time: %r" % clock)
    return h * 60 + m


def to_clock(minutes):
    """Inverse of to_minutes for 0 <= minutes < 1440, e.g. 425 -> "07:05"."""
    return "%02d:%02d" % divmod(minutes, 60)


def first_index(times, t):
    """Index of the first element >= t in the ascending list `times` (which may be empty and
    may repeat values); len(times) when every element is < t. Binary search."""
    lo, hi = 0, len(times) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if times[mid] < t:
            lo = mid + 1
        else:
            hi = mid
    return lo


def next_departure(times, t):
    """The first departure at or after minute t in the ascending timetable `times`, or None
    when the last one has already left."""
    i = first_index(times, t)
    return times[i] if i < len(times) else None


def count_between(times, start, end):
    """How many departures d of `times` have start <= d < end (0 when end <= start)."""
    if end <= start:
        return 0
    return first_index(times, end) - first_index(times, start)
'''

REPORT = ("After the last bus of the day has gone, next_departure still answers with that last bus (at 23:00 "
          "it says 22:40) instead of None. count_between also seems to miss the last departure of the day.")

PROMPT = ("This Python module has a bug report against it.\n\n```python\n" + BUGGY.strip("\n") + "\n```\n\n"
          "Report from a user: " + REPORT + "\n\n"
          "Find and fix the bug(s). Reply with the complete corrected module in one Python code block, "
          "keeping every name and signature.")


def _edit(source, *changes):
    for old, new in changes:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    return source


HI_OLD = "lo, hi = 0, len(times) - 1\n"

REFERENCE = _edit(BUGGY, (HI_OLD, "lo, hi = 0, len(times)\n"))

MUTANTS = [
    BUGGY,
    # a special case in next_departure only: first_index and count_between stay wrong
    _edit(BUGGY, ("    i = first_index(times, t)\n",
                  "    if not times or t > times[-1]:\n        return None\n    i = first_index(times, t)\n")),
    # hi = len(times) with a <= loop: reads past the end
    _edit(BUGGY, (HI_OLD, "lo, hi = 0, len(times)\n"), ("while lo < hi:", "while lo <= hi:")),
    # a correction after the loop that forgets the empty list
    _edit(BUGGY, ("            hi = mid\n    return lo\n",
                  "            hi = mid\n    return lo + 1 if times[lo] < t else lo\n")),
]


def check(ns):
    import bisect
    to_minutes, to_clock = ns["to_minutes"], ns["to_clock"]
    first_index, next_departure, count_between = ns["first_index"], ns["next_departure"], ns["count_between"]
    assert to_minutes("00:00") == 0 and to_minutes("23:59") == 1439 and to_minutes("07:05") == 425
    assert to_clock(425) == "07:05" and to_clock(0) == "00:00" and to_clock(1439) == "23:59"
    for bad in ("24:00", "7:05", "12:60", "1205", "ab:cd", "12:5", "", "12:05:00"):
        try:
            to_minutes(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("to_minutes(%r) must raise ValueError" % bad)
    times = [to_minutes(c) for c in ("06:00", "06:30", "07:15", "07:15", "09:00", "22:40")]
    assert next_departure(times, to_minutes("23:00")) is None, "no bus after the last one"
    assert first_index(times, to_minutes("23:00")) == 6
    assert next_departure(times, to_minutes("22:40")) == 1360
    assert next_departure(times, to_minutes("06:10")) == 390
    assert next_departure(times, 390) == 390
    assert next_departure(times, 0) == 360 and first_index(times, 0) == 0
    assert first_index(times, 435) == 2, "the first of equal values"
    assert first_index(times, 436) == 4
    assert count_between(times, 390, 540) == 3
    assert count_between(times, 0, 1440) == 6, "the last departure counts"
    assert count_between(times, 541, 1440) == 1
    assert count_between(times, 435, 436) == 2
    assert count_between(times, 1361, 1440) == 0
    assert count_between(times, 500, 400) == 0 and count_between(times, 435, 435) == 0
    assert next_departure([], 5) is None and first_index([], 5) == 0 and count_between([], 0, 100) == 0
    assert first_index([10], 11) == 1 and first_index([10], 10) == 0 and first_index([10], 9) == 0
    grid = [3 * (i // 2) for i in range(41)]
    for t in range(-2, 66):
        assert first_index(grid, t) == bisect.bisect_left(grid, t), "first_index(grid, %d)" % t
        assert count_between(grid, t, t + 7) == bisect.bisect_left(grid, t + 7) - bisect.bisect_left(grid, t)
