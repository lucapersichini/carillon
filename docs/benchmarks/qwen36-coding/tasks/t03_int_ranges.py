ID = "t03-int-ranges"
TIER = 1
ENTRY = ["compress", "expand"]
PROMPT = """Write two Python functions for a compact text form of a set of integers.

`compress(nums: list[int]) -> str` takes integers in any order, possibly repeated and possibly negative, and returns the distinct values in increasing order, separated by commas with no spaces. A run of three or more consecutive integers is written "first-last"; runs of one or two integers are written as single numbers. Examples: compress([1, 2, 3, 5, 7, 8]) == "1-3,5,7,8"; compress([3, 1, 2, 2]) == "1-3"; compress([-3, -2, -1, 0]) == "-3-0"; compress([-5, -4, -3]) == "-5--3"; compress([]) == "".

`expand(text: str) -> list[int]` goes the other way: it returns the sorted list of the distinct integers that the text names. The text is "" (no integers) or comma-separated items, each either an integer (an optional "-" followed by one or more digits 0-9) or a range "a-b" of two such integers with a <= b, meaning every integer from a to b inclusive. Items may overlap and come in any order: expand("5,1-3,2") == [1, 2, 3, 5]; expand("-5--3") == [-5, -4, -3]; expand("2-2") == [2]; expand("") == [].
expand raises ValueError for a malformed item (an empty item as in "1,,2" or "1,", any space, a "+" sign, or anything else that is not one of the two forms above) and for a range with a > b (as in "3-1")."""

REFERENCE = '''
import re

_ITEM = re.compile(r"(-?[0-9]+)(?:-(-?[0-9]+))?")


def compress(nums):
    vals = sorted(set(nums))
    parts = []
    i = 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[j] + 1:
            j += 1
        if j - i >= 2:
            parts.append("%d-%d" % (vals[i], vals[j]))
        else:
            parts.extend(str(v) for v in vals[i:j + 1])
        i = j + 1
    return ",".join(parts)


def expand(text):
    if text == "":
        return []
    out = set()
    for item in text.split(","):
        m = _ITEM.fullmatch(item)
        if not m:
            raise ValueError("bad item %r" % item)
        a = int(m.group(1))
        b = int(m.group(2)) if m.group(2) is not None else a
        if a > b:
            raise ValueError("descending range %r" % item)
        out.update(range(a, b + 1))
    return sorted(out)
'''

_GOOD_COMPRESS = '''
def compress(nums):
    vals = sorted(set(nums))
    parts, i = [], 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[j] + 1:
            j += 1
        if j - i >= 2:
            parts.append("%d-%d" % (vals[i], vals[j]))
        else:
            parts.extend(str(v) for v in vals[i:j + 1])
        i = j + 1
    return ",".join(parts)
'''

_GOOD_EXPAND = '''
import re


def expand(text):
    if text == "":
        return []
    out = set()
    for item in text.split(","):
        m = re.fullmatch(r"(-?[0-9]+)(?:-(-?[0-9]+))?", item)
        if not m:
            raise ValueError("bad item")
        a = int(m.group(1))
        b = int(m.group(2)) if m.group(2) is not None else a
        if a > b:
            raise ValueError("descending")
        out.update(range(a, b + 1))
    return sorted(out)
'''

MUTANTS = [
    # a run of two is written as a range
    '''
def compress(nums):
    vals = sorted(set(nums))
    parts, i = [], 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[j] + 1:
            j += 1
        if j > i:
            parts.append("%d-%d" % (vals[i], vals[j]))
        else:
            parts.append(str(vals[i]))
        i = j + 1
    return ",".join(parts)
''' + _GOOD_EXPAND,
    # repeated values are not removed
    '''
def compress(nums):
    vals = sorted(nums)
    parts, i = [], 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1] == vals[j] + 1:
            j += 1
        if j - i >= 2:
            parts.append("%d-%d" % (vals[i], vals[j]))
        else:
            parts.extend(str(v) for v in vals[i:j + 1])
        i = j + 1
    return ",".join(parts)
''' + _GOOD_EXPAND,
    # splitting on "-" breaks negative numbers
    _GOOD_COMPRESS + '''

def expand(text):
    if text == "":
        return []
    out = set()
    for item in text.split(","):
        parts = item.split("-")
        if len(parts) == 2 and parts[0]:
            a, b = int(parts[0]), int(parts[1])
        else:
            a = b = int(item)
        if a > b:
            raise ValueError("descending")
        out.update(range(a, b + 1))
    return sorted(out)
''',
    # int() lets "+1" and " 1" through
    _GOOD_COMPRESS + '''

def expand(text):
    if text == "":
        return []
    out = set()
    for item in text.split(","):
        k = item.find("-", 1)
        if k == -1:
            a = b = int(item)
        else:
            a, b = int(item[:k]), int(item[k + 1:])
        if a > b:
            raise ValueError("descending")
        out.update(range(a, b + 1))
    return sorted(out)
''',
    # a descending range silently names nothing
    _GOOD_COMPRESS + '''
import re


def expand(text):
    if text == "":
        return []
    out = set()
    for item in text.split(","):
        m = re.fullmatch(r"(-?[0-9]+)(?:-(-?[0-9]+))?", item)
        if not m:
            raise ValueError("bad item")
        a = int(m.group(1))
        b = int(m.group(2)) if m.group(2) is not None else a
        out.update(range(a, b + 1))
    return sorted(out)
''',
]


def check(ns):
    compress, expand = ns["compress"], ns["expand"]
    cases = [
        ([], ""),
        ([5], "5"),
        ([1, 2], "1,2"),
        ([2, 1], "1,2"),
        ([1, 2, 3], "1-3"),
        ([1, 2, 3, 5, 7, 8], "1-3,5,7,8"),
        ([3, 1, 2, 2], "1-3"),
        ([4, 4, 4], "4"),
        ([-3, -2, -1, 0], "-3-0"),
        ([-5, -4, -3], "-5--3"),
        ([0, -1], "-1,0"),
        ([1, 3, 5], "1,3,5"),
        ([1, 2, 4, 5, 6, 8, 9], "1,2,4-6,8,9"),
        ([10, 9, 8, 8, 20, 22, 21, -1], "-1,8-10,20-22"),
        ([7, 1, 2, 2, 1, 7, 8, 9], "1,2,7-9"),
        (list(range(-1000, 1001)), "-1000-1000"),
        (list(range(0, 100, 2)), ",".join(str(v) for v in range(0, 100, 2))),
    ]
    for nums, want in cases:
        got = compress(list(nums))
        assert got == want, "compress(%r) must be %r, not %r" % (nums[:20], want, got)
    expands = [
        ("", []),
        ("5", [5]),
        ("-2", [-2]),
        ("0", [0]),
        ("2-2", [2]),
        ("1-3,5,7,8", [1, 2, 3, 5, 7, 8]),
        ("5,1-3,2", [1, 2, 3, 5]),
        ("-5--3", [-5, -4, -3]),
        ("-3-0", [-3, -2, -1, 0]),
        ("-1-1", [-1, 0, 1]),
        ("10-12,-1", [-1, 10, 11, 12]),
        ("3,3,3", [3]),
        ("1-10,4-6", list(range(1, 11))),
        ("-1000-1000", list(range(-1000, 1001))),
        ("123456", [123456]),
    ]
    for text, want in expands:
        got = expand(text)
        assert got == want, "expand(%r) must be %r, not %r" % (text, want[:20], got[:20] if isinstance(got, list) else got)
    for nums, _ in cases:
        assert expand(compress(nums)) == sorted(set(nums)), "expand(compress(x)) must give the sorted distinct x"
    for text in ["1-3,5,7,8", "-5--3", "-3-0", "-10,-8--6,0,1,3-9"]:
        assert compress(expand(text)) == text, "compress(expand(%r)) must give it back" % text
    for bad in ["1,,2", "1,", ",1", ",", " 1", "1 ", "1, 2", "+1", "1-+2", "1-", "-", "1-2-3", "a", "3-1", "-1--3",
                "1.5", "--1", "1--", "0x10", "1-2,", "5-4,1"]:
        try:
            expand(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("expand(%r) must raise ValueError" % bad)
