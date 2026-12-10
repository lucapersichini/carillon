ID = "t09-durations"
TIER = 1
ENTRY = ["parse_duration", "format_duration"]
PROMPT = """Write two Python functions for durations written like "1d2h30m15s".

`parse_duration(text: str) -> int` returns the number of seconds. The text is one or more parts; each part is a number (one or more digits 0-9) followed immediately by a unit: "d" (86400 seconds), "h" (3600), "m" (60) or "s" (1). The units must come in that order (d before h before m before s), each at most once, and any of them may be left out. Nothing else is allowed, not even spaces. Numbers are not limited (parse_duration("90m") == 5400). Examples: parse_duration("1h30m") == 5400, parse_duration("90s") == 90, parse_duration("2d0h5s") == 172805, parse_duration("0s") == 0.
parse_duration raises ValueError if the text is empty, a number has no unit ("1h30"), a unit has no number ("h", "1hm"), a unit is unknown or uppercase ("5x", "5H"), a unit repeats ("1m2m") or comes out of order ("1s1m"), or the text has any other character (spaces, signs, dots, newlines).

`format_duration(seconds: int) -> str` returns the shortest such text for a non-negative number of seconds: as many whole days as possible, then hours, then minutes, then seconds, leaving out every unit whose count is 0; 0 is written "0s". Examples: format_duration(3600) == "1h", format_duration(90061) == "1d1h1m1s", format_duration(86460) == "1d1m". format_duration raises ValueError if seconds < 0."""

REFERENCE = '''
import re

_PATTERN = re.compile(r"(?:([0-9]+)d)?(?:([0-9]+)h)?(?:([0-9]+)m)?(?:([0-9]+)s)?")


def parse_duration(text):
    m = _PATTERN.fullmatch(text)
    if not text or not m:
        raise ValueError("bad duration %r" % (text,))
    return sum(int(g or 0) * size for g, size in zip(m.groups(), (86400, 3600, 60, 1)))


def format_duration(seconds):
    if seconds < 0:
        raise ValueError("negative duration")
    if seconds == 0:
        return "0s"
    parts = []
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60), ("s", 1)):
        count, seconds = divmod(seconds, size)
        if count:
            parts.append("%d%s" % (count, unit))
    return "".join(parts)
'''

_GOOD_PARSE = '''
import re


def parse_duration(text):
    m = re.fullmatch(r"(?:([0-9]+)d)?(?:([0-9]+)h)?(?:([0-9]+)m)?(?:([0-9]+)s)?", text)
    if not text or not m:
        raise ValueError("bad duration")
    return sum(int(g or 0) * size for g, size in zip(m.groups(), (86400, 3600, 60, 1)))
'''

_GOOD_FORMAT = '''
def format_duration(seconds):
    if seconds < 0:
        raise ValueError("negative")
    if seconds == 0:
        return "0s"
    parts = []
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60), ("s", 1)):
        count, seconds = divmod(seconds, size)
        if count:
            parts.append("%d%s" % (count, unit))
    return "".join(parts)
'''

MUTANTS = [
    # findall: order, repeats and stray characters are not checked
    r'''
import re

_UNITS = {"d": 86400, "h": 3600, "m": 60, "s": 1}


def parse_duration(text):
    parts = re.findall(r"(\d+)([dhms])", text)
    if not parts:
        raise ValueError("no parts")
    return sum(int(n) * _UNITS[u] for n, u in parts)
''' + _GOOD_FORMAT,
    # a repeated unit passes the order check
    '''
_UNITS = {"d": 86400, "h": 3600, "m": 60, "s": 1}


def parse_duration(text):
    if not text:
        raise ValueError("empty")
    total, last, num = 0, -1, ""
    for ch in text:
        if ch in "0123456789":
            num += ch
        elif ch in "dhms":
            if not num:
                raise ValueError("unit without number")
            idx = "dhms".index(ch)
            if idx < last:
                raise ValueError("out of order")
            last = idx
            total += int(num) * _UNITS[ch]
            num = ""
        else:
            raise ValueError("bad character")
    if num:
        raise ValueError("number without unit")
    return total
''' + _GOOD_FORMAT,
    # 0 is formatted as the empty string
    _GOOD_PARSE + '''

def format_duration(seconds):
    if seconds < 0:
        raise ValueError("negative")
    parts = []
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60), ("s", 1)):
        count, seconds = divmod(seconds, size)
        if count:
            parts.append("%d%s" % (count, unit))
    return "".join(parts)
''',
    # zero units after the first one are kept
    _GOOD_PARSE + '''

def format_duration(seconds):
    if seconds < 0:
        raise ValueError("negative")
    if seconds == 0:
        return "0s"
    out, started = "", False
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60), ("s", 1)):
        count, seconds = divmod(seconds, size)
        if count or started:
            out += "%d%s" % (count, unit)
            started = True
    return out
''',
]


def check(ns):
    parse, fmt = ns["parse_duration"], ns["format_duration"]
    parses = [
        ("1h30m", 5400), ("90s", 90), ("2d0h5s", 172805), ("0s", 0), ("1d", 86400), ("5m", 300), ("90m", 5400),
        ("1d2h3m4s", 93784), ("0d0h0m0s", 0), ("007m", 420), ("100000d", 8640000000), ("1h90m", 9000),
        ("2d3s", 172803), ("1h1s", 3601), ("3d4m", 259440), ("12h", 43200), ("59m59s", 3599),
    ]
    for text, want in parses:
        got = parse(text)
        assert got == want, "parse_duration(%r) must be %d, not %r" % (text, want, got)
    for bad in ["", "1h30", "h", "1hm", "5x", "5H", "1M", "1m2m", "1s1m", "1h1d", "1d1d", "1h 30m", " 1h", "1h ",
                "-5s", "+5s", "1.5h", "s5", "1h-30m", "1s\n", "5ss", "1d2h3m4s5", "m", "1h,30m", "1_000s"]:
        try:
            parse(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("parse_duration(%r) must raise ValueError" % bad)
    formats = [
        (0, "0s"), (1, "1s"), (59, "59s"), (60, "1m"), (61, "1m1s"), (3599, "59m59s"), (3600, "1h"), (3601, "1h1s"),
        (86399, "23h59m59s"), (86400, "1d"), (86460, "1d1m"), (90061, "1d1h1m1s"), (172805, "2d5s"),
        (1000000, "11d13h46m40s"), (86400 * 400 + 7200, "400d2h"),
    ]
    for seconds, want in formats:
        got = fmt(seconds)
        assert got == want, "format_duration(%d) must be %r, not %r" % (seconds, want, got)
    for seconds in list(range(0, 200)) + [3599, 3600, 3661, 86399, 86401, 90061, 10 ** 9, 10 ** 12 + 1]:
        assert parse(fmt(seconds)) == seconds, "parse_duration(format_duration(%d)) must be %d" % (seconds, seconds)
    for seconds in (-1, -60, -86400):
        try:
            fmt(seconds)
        except ValueError:
            pass
        else:
            raise AssertionError("format_duration(%d) must raise ValueError" % seconds)
