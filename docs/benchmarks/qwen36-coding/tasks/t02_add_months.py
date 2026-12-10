ID = "t02-add-months"
TIER = 1
ENTRY = ["add_months"]
PROMPT = """Write a Python function `add_months(date: str, months: int) -> str` that moves a date of the Gregorian calendar by a whole number of months. Any standard-library module may be used.

`date` is written "YYYY-MM-DD": exactly four digits, "-", exactly two digits, "-", exactly two digits, and nothing before or after. It must be a real date with a year from 1 to 9999. `months` may be positive, negative or zero. The result is a date written the same way (the year always with four digits, e.g. "0999-12-31").
The month moves by `months`, crossing year boundaries as needed; the day of the month stays the same unless the target month is shorter, in which case the result is that month's last day: add_months("2024-01-31", 1) == "2024-02-29", add_months("2023-01-31", 1) == "2023-02-28", add_months("2024-03-31", -1) == "2024-02-29", add_months("2024-12-15", 1) == "2025-01-15".
Leap years are the years divisible by 4, except the years divisible by 100 that are not divisible by 400 (1900 is not a leap year, 2000 is).
Raise ValueError if `date` is not written exactly that way (e.g. "2024-1-05", "2024/01/05"), if it is not a real date (e.g. "2023-02-29", "2024-13-01", "2024-04-31", "2024-00-10", "2024-05-00", "0000-01-01"), or if the result's year falls outside 1..9999."""

REFERENCE = '''
import re

_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def _leap(y):
    return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)


def _month_days(y, m):
    return 29 if m == 2 and _leap(y) else _DAYS[m - 1]


def add_months(date, months):
    if not isinstance(date, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", date):
        raise ValueError("not YYYY-MM-DD: %r" % (date,))
    y, m, d = int(date[:4]), int(date[5:7]), int(date[8:])
    if y < 1 or not 1 <= m <= 12 or not 1 <= d <= _month_days(y, m):
        raise ValueError("no such date: %r" % date)
    y2, m2 = divmod(y * 12 + (m - 1) + months, 12)
    m2 += 1
    if not 1 <= y2 <= 9999:
        raise ValueError("year out of range")
    return "%04d-%02d-%02d" % (y2, m2, min(d, _month_days(y2, m2)))
'''

_TAIL = '''
    y2, m2 = divmod(y * 12 + (m - 1) + months, 12)
    m2 += 1
    if not 1 <= y2 <= 9999:
        raise ValueError("year out of range")
'''

MUTANTS = [
    # every year divisible by 4 is a leap year
    '''
import re

_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def _month_days(y, m):
    return 29 if m == 2 and y % 4 == 0 else _DAYS[m - 1]


def add_months(date, months):
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", date):
        raise ValueError("format")
    y, m, d = int(date[:4]), int(date[5:7]), int(date[8:])
    if y < 1 or not 1 <= m <= 12 or not 1 <= d <= _month_days(y, m):
        raise ValueError("no such date")
''' + _TAIL + '''
    return "%04d-%02d-%02d" % (y2, m2, min(d, _month_days(y2, m2)))
''',
    # the year is not padded to four digits
    '''
import re

_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def _month_days(y, m):
    leap = y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)
    return 29 if m == 2 and leap else _DAYS[m - 1]


def add_months(date, months):
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", date):
        raise ValueError("format")
    y, m, d = int(date[:4]), int(date[5:7]), int(date[8:])
    if y < 1 or not 1 <= m <= 12 or not 1 <= d <= _month_days(y, m):
        raise ValueError("no such date")
''' + _TAIL + '''
    return "%d-%02d-%02d" % (y2, m2, min(d, _month_days(y2, m2)))
''',
    # the day is not clamped to the end of a shorter month
    '''
import re

_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def _month_days(y, m):
    leap = y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)
    return 29 if m == 2 and leap else _DAYS[m - 1]


def add_months(date, months):
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", date):
        raise ValueError("format")
    y, m, d = int(date[:4]), int(date[5:7]), int(date[8:])
    if y < 1 or not 1 <= m <= 12 or not 1 <= d <= _month_days(y, m):
        raise ValueError("no such date")
''' + _TAIL + '''
    return "%04d-%02d-%02d" % (y2, m2, d)
''',
    # strptime accepts one-digit months and days
    '''
from datetime import datetime


def _month_days(y, m):
    leap = y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)
    return [31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][m - 1]


def add_months(date, months):
    parsed = datetime.strptime(date, "%Y-%m-%d")
    y, m, d = parsed.year, parsed.month, parsed.day
''' + _TAIL + '''
    return "%04d-%02d-%02d" % (y2, m2, min(d, _month_days(y2, m2)))
''',
    # the input day is only checked against 1..31
    '''
import re

_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def _month_days(y, m):
    leap = y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)
    return 29 if m == 2 and leap else _DAYS[m - 1]


def add_months(date, months):
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", date):
        raise ValueError("format")
    y, m, d = int(date[:4]), int(date[5:7]), int(date[8:])
    if y < 1 or not 1 <= m <= 12 or not 1 <= d <= 31:
        raise ValueError("no such date")
''' + _TAIL + '''
    return "%04d-%02d-%02d" % (y2, m2, min(d, _month_days(y2, m2)))
''',
]


def _raises(exc, fn, *args):
    try:
        fn(*args)
    except exc:
        return True
    return False


def check(ns):
    f = ns["add_months"]
    cases = [
        ("2024-01-31", 1, "2024-02-29"),
        ("2023-01-31", 1, "2023-02-28"),
        ("2024-03-31", -1, "2024-02-29"),
        ("2024-12-15", 1, "2025-01-15"),
        ("2024-01-15", -1, "2023-12-15"),
        ("2024-05-31", 0, "2024-05-31"),
        ("2024-10-31", 1, "2024-11-30"),
        ("2024-08-31", -2, "2024-06-30"),
        ("2024-07-04", -25, "2022-06-04"),
        ("2024-01-31", 1200, "2124-01-31"),
        ("1900-01-29", 1, "1900-02-28"),
        ("2100-03-31", -1, "2100-02-28"),
        ("2000-01-30", 1, "2000-02-29"),
        ("2000-02-29", 12, "2001-02-28"),
        ("2000-02-29", -48, "1996-02-29"),
        ("1600-02-29", -1, "1600-01-29"),
        ("0004-02-29", 1, "0004-03-29"),
        ("0999-12-31", 1, "1000-01-31"),
        ("1000-01-31", -1, "0999-12-31"),
        ("0001-01-01", 0, "0001-01-01"),
        ("0001-12-31", -11, "0001-01-31"),
        ("9999-12-31", 0, "9999-12-31"),
        ("9998-12-31", 12, "9999-12-31"),
        ("2023-11-30", 3, "2024-02-29"),
    ]
    for date, months, want in cases:
        got = f(date, months)
        assert got == want, "add_months(%r, %d) must be %r, not %r" % (date, months, want, got)
    bad_dates = ["2023-02-29", "1900-02-29", "2024-13-01", "2024-04-31", "2024-00-10", "2024-05-00", "0000-01-01",
                 "2024-1-05", "2024-01-5", "24-01-05", "2024/01/05", "2024-01-05 ", " 2024-01-05", "2024-+1-05",
                 "2024-01-0x", "", "20240105", "2024-001-05"]
    for bad in bad_dates:
        for months in (1, 0):
            assert _raises(ValueError, f, bad, months), "add_months(%r, %d) must raise ValueError" % (bad, months)
    for date, months in [("9999-12-01", 1), ("0001-01-15", -1), ("0001-03-01", -3), ("5000-06-15", 60000), ("5000-06-15", -60000)]:
        assert _raises(ValueError, f, date, months), "add_months(%r, %d) must raise ValueError (year out of range)" % (date, months)
