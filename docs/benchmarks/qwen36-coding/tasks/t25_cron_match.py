ID = "t25-cron-match"
TIER = 3
ENTRY = ["matches", "next_run"]
PROMPT = """Write two Python functions for 5-field cron expressions, using naive `datetime.datetime` values.

`matches(expr: str, when: datetime) -> bool`: whether `when` (its seconds and microseconds are ignored) is matched.
`next_run(expr: str, after: datetime) -> datetime`: the earliest datetime strictly later than `after`, with second and microsecond 0, that matches. If there is none at most 366 days after `after`, raise ValueError.

An expression is exactly 5 fields separated by whitespace (leading/trailing whitespace ignored):
minute (0-59), hour (0-23), day of month (1-31), month (1-12), day of week (0-7, where 0 and 7 are both Sunday, 1 is Monday).
Month names JAN..DEC and day names SUN..SAT (case-insensitive) may be used instead of numbers in those two fields only, also as range ends ("MON-FRI").

A field is a comma-separated list of items; an item is one of:
- "*": every value of the field;
- "N": one value;
- "A-B": A to B inclusive, A <= B;
- "*/S" or "A-B/S": every S-th value of that range counted from its first value ("10-30/7" is 10, 17, 24; "*/6" in hours is 0, 6, 12, 18). S >= 1.

Day rule: minute, hour and month must match. If neither the day-of-month field nor the day-of-week field is exactly "*", the day matches when EITHER of them matches; otherwise (at least one of them is exactly "*") the day matches when both match. A field like "*/2" is not exactly "*".

Both functions raise ValueError for a malformed expression: not 5 fields, an empty item, a value outside the field's range, A > B, a step of 0 or a missing step, a step after a single value ("5/10"), a name in the wrong field or an unknown name, or any other text.

Example: "30 4 1,15 * FRI" matches 04:30 on the 1st and 15th of every month and on every Friday."""

REFERENCE = '''
import datetime

_BOUNDS = [(0, 59), (0, 23), (1, 31), (1, 12), (0, 7)]
_NAMES = [
    {},
    {},
    {},
    {n: i + 1 for i, n in enumerate("JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split())},
    {n: i for i, n in enumerate("SUN MON TUE WED THU FRI SAT".split())},
]


def _value(text, index):
    names = _NAMES[index]
    if text.upper() in names:
        return names[text.upper()]
    if not text.isdigit() or not text.isascii():
        raise ValueError("bad value %r" % text)
    value = int(text)
    lo, hi = _BOUNDS[index]
    if not lo <= value <= hi:
        raise ValueError("value out of range %r" % text)
    return value


def _field(text, index):
    values = set()
    for item in text.split(","):
        if not item:
            raise ValueError("empty item")
        base, slash, step_text = item.partition("/")
        if base == "*":
            lo, hi = _BOUNDS[index]
        elif "-" in base:
            a, _, b = base.partition("-")
            lo, hi = _value(a, index), _value(b, index)
            if lo > hi:
                raise ValueError("A > B")
        else:
            if slash:
                raise ValueError("step after a single value")
            lo = hi = _value(base, index)
        step = 1
        if slash:
            if not step_text.isdigit() or not step_text.isascii() or int(step_text) < 1:
                raise ValueError("bad step")
            step = int(step_text)
        values.update(range(lo, hi + 1, step))
    if index == 4 and 7 in values:
        values.discard(7)
        values.add(0)
    return values


def _parse(expr):
    fields = expr.split()
    if len(fields) != 5:
        raise ValueError("need 5 fields")
    sets = [_field(f, i) for i, f in enumerate(fields)]
    both = fields[2] != "*" and fields[4] != "*"
    return sets, both


def _day_ok(spec, when):
    sets, both = spec
    dom = when.day in sets[2]
    dow = when.isoweekday() % 7 in sets[4]
    return (dom or dow) if both else (dom and dow)


def _match(spec, when):
    sets = spec[0]
    return when.minute in sets[0] and when.hour in sets[1] and when.month in sets[3] and _day_ok(spec, when)


def matches(expr, when):
    return _match(_parse(expr), when)


def next_run(expr, after):
    spec = _parse(expr)
    sets = spec[0]
    limit = after + datetime.timedelta(days=366)
    t = after.replace(second=0, microsecond=0) + datetime.timedelta(minutes=1)
    while t <= limit:
        if t.month not in sets[3]:
            t = (t.replace(day=1, hour=0, minute=0) + datetime.timedelta(days=32)).replace(day=1)
        elif not _day_ok(spec, t):
            t = t.replace(hour=0, minute=0) + datetime.timedelta(days=1)
        elif t.hour not in sets[1]:
            t = t.replace(minute=0) + datetime.timedelta(hours=1)
        elif t.minute not in sets[0]:
            t += datetime.timedelta(minutes=1)
        else:
            return t
    raise ValueError("no run within 366 days")
'''

MUTANTS = [
    # Python's weekday numbering (Monday = 0)
    REFERENCE.replace("dow = when.isoweekday() % 7 in sets[4]", "dow = when.weekday() in sets[4]"),
    # day of month and day of week always both required
    REFERENCE.replace("return (dom or dow) if both else (dom and dow)", "return dom and dow"),
    # 7 is not accepted as Sunday
    REFERENCE.replace("_BOUNDS = [(0, 59), (0, 23), (1, 31), (1, 12), (0, 7)]", "_BOUNDS = [(0, 59), (0, 23), (1, 31), (1, 12), (0, 6)]"),
    # steps counted from 0 instead of the range start
    REFERENCE.replace("        values.update(range(lo, hi + 1, step))", "        values.update(v for v in range(lo, hi + 1) if v % step == 0)"),
    # next_run may return `after` itself
    REFERENCE.replace("    t = after.replace(second=0, microsecond=0) + datetime.timedelta(minutes=1)", '''    t = after.replace(second=0, microsecond=0)
    if t < after:
        t += datetime.timedelta(minutes=1)'''),
    # a field starting with "*" counts as unrestricted
    REFERENCE.replace('''both = fields[2] != "*" and fields[4] != "*"''', '''both = not fields[2].startswith("*") and not fields[4].startswith("*")'''),
    # names are case-sensitive
    REFERENCE.replace('''    if text.upper() in names:
        return names[text.upper()]''', '''    if text in names:
        return names[text]'''),
    # no 366-day limit for a rare match: searches 5 years
    REFERENCE.replace("limit = after + datetime.timedelta(days=366)", "limit = after + datetime.timedelta(days=5 * 366)"),
]


def check(ns):
    import datetime
    import random
    matches, next_run = ns["matches"], ns["next_run"]
    D = datetime.datetime

    def raises(fn, *args):
        try:
            fn(*args)
        except ValueError:
            return
        except Exception as e:
            raise AssertionError("%r: %s instead of ValueError" % (args, type(e).__name__))
        raise AssertionError("%r must raise ValueError" % (args,))

    def cron_dow(t):
        return t.isoweekday() % 7

    cases = {
        "* * * * *": lambda t: True,
        "*/15 9-17 * * MON-FRI": lambda t: t.minute % 15 == 0 and 9 <= t.hour <= 17 and 1 <= cron_dow(t) <= 5,
        "0 0 1,15 * *": lambda t: t.minute == 0 and t.hour == 0 and t.day in (1, 15),
        "30 4 1,15 * 5": lambda t: t.minute == 30 and t.hour == 4 and (t.day in (1, 15) or cron_dow(t) == 5),
        "0 12 * JAN,jul sun": lambda t: t.minute == 0 and t.hour == 12 and t.month in (1, 7) and cron_dow(t) == 0,
        "10-30/7 */6 * * *": lambda t: t.minute in (10, 17, 24) and t.hour in (0, 6, 12, 18),
        "5 0 * * 7": lambda t: t.minute == 5 and t.hour == 0 and cron_dow(t) == 0,
        "0 0 */10 * 1-5/2": lambda t: t.minute == 0 and t.hour == 0 and (t.day in (1, 11, 21, 31) or cron_dow(t) in (1, 3, 5)),
        "59 23 31 DEC-dec *": lambda t: (t.month, t.day, t.hour, t.minute) == (12, 31, 23, 59),
        " 0  8 * 2-4 * ": lambda t: t.minute == 0 and t.hour == 8 and 2 <= t.month <= 4,
        "0,30 * 13 * Fri": lambda t: t.minute in (0, 30) and (t.day == 13 or cron_dow(t) == 5),
        "1-3,58-59 22-23,0 * * 5-7": lambda t: t.minute in (1, 2, 3, 58, 59) and t.hour in (22, 23, 0) and cron_dow(t) in (5, 6, 0),
        "0 9 1-7 * */1": lambda t: t.minute == 0 and t.hour == 9,
        "0 9 * * sat,SUN": lambda t: t.minute == 0 and t.hour == 9 and cron_dow(t) in (6, 0),
    }
    rng = random.Random(25)
    samples = []
    for _ in range(700):
        samples.append(D(rng.randint(2024, 2027), rng.randint(1, 12), rng.randint(1, 28),
                         rng.choice([0, 4, 6, 8, 9, 12, 13, 17, 18, 22, 23, rng.randint(0, 23)]),
                         rng.choice([0, 1, 5, 10, 15, 17, 24, 30, 45, 59, rng.randint(0, 59)]), rng.randint(0, 59)))
    samples += [D(2025, 12, 31, 23, 59), D(2024, 1, 31, 0, 0), D(2026, 7, 5, 12, 0), D(2025, 6, 13, 4, 30), D(2025, 6, 1, 4, 30, 59, 999)]
    for expr, want in cases.items():
        for t in samples:
            assert matches(expr, t) == want(t), (expr, t, want(t))

    def brute(want, after, minutes):
        t = after.replace(second=0, microsecond=0) + datetime.timedelta(minutes=1)
        for _ in range(minutes):
            if want(t):
                return t
            t += datetime.timedelta(minutes=1)
        raise AssertionError("brute force found nothing")

    for expr in ["* * * * *", "*/15 9-17 * * MON-FRI", "10-30/7 */6 * * *", "0 0 */10 * 1-5/2", "0,30 * 13 * Fri", "1-3,58-59 22-23,0 * * 5-7"]:
        for _ in range(6):
            after = D(2025, rng.randint(1, 12), rng.randint(1, 28), rng.randint(0, 23), rng.randint(0, 59), rng.choice([0, 0, 30]))
            assert next_run(expr, after) == brute(cases[expr], after, 6 * 1440), (expr, after)

    assert next_run("30 10 * * *", D(2025, 1, 1, 10, 30)) == D(2025, 1, 2, 10, 30), "strictly later"
    assert next_run("30 10 * * *", D(2025, 1, 1, 10, 29, 59)) == D(2025, 1, 1, 10, 30)
    assert next_run("30 10 * * *", D(2025, 1, 1, 10, 30, 0, 1)) == D(2025, 1, 2, 10, 30)
    assert next_run("0 0 * * *", D(2025, 12, 31, 23, 59)) == D(2026, 1, 1, 0, 0)
    assert next_run("0 0 1 1 *", D(2025, 6, 15, 12, 0)) == D(2026, 1, 1, 0, 0)
    assert next_run("59 23 31 DEC-dec *", D(2025, 12, 31, 23, 59)) == D(2026, 12, 31, 23, 59)
    assert next_run("0 0 29 2 *", D(2027, 3, 1)) == D(2028, 2, 29)
    assert next_run("0 0 31 4 1", D(2025, 1, 1)) == D(2025, 4, 7), "either day field"
    assert next_run("0 12 * JAN,jul sun", D(2025, 2, 1)) == D(2025, 7, 6, 12, 0)
    assert next_run("5 0 * * 7", D(2025, 6, 2)) == D(2025, 6, 8, 0, 5)
    raises(next_run, "0 0 29 2 *", D(2028, 3, 1))
    raises(next_run, "0 0 30 2 *", D(2025, 1, 1))
    raises(next_run, "0 0 31 4,6 *", D(2025, 1, 1))

    for bad in ["", "* * * *", "* * * * * *", "60 * * * *", "* 24 * * *", "* * 0 * *", "* * 32 * *", "* * * 13 *",
                "* * * 0 *", "* * * * 8", "5-3 * * * *", "*/0 * * * *", "5/10 * * * *", "1,,2 * * * *", "1, * * * *",
                "* * * FOO *", "* * * * MONDAY", "JAN * * * *", "* * MON * *", "* * * * SUN-", "a * * * *", "-5 * * * *",
                "*/ * * * *", "1-5/ * * * *", "*/x * * * *", "1-2-3 * * * *", "* * * DEC-JAN *", "*/-1 * * * *", "** * * * *"]:
        raises(matches, bad, D(2025, 1, 1))
        raises(next_run, bad, D(2025, 1, 1))
