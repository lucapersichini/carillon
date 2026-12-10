```python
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
    lo, hi = 0, len(times)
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
```