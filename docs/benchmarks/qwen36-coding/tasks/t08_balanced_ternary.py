ID = "t08-balanced-ternary"
TIER = 1
ENTRY = ["to_bt", "from_bt"]
PROMPT = """Balanced ternary writes an integer in powers of 3 with the digit values -1, 0 and +1, written here as the characters "-", "0" and "+", most significant digit first. For example 5 = 9 - 3 - 1 is "+--", 8 = 9 - 1 is "+0-", -5 = -9 + 3 + 1 is "-++", and 0 is "0". Negative numbers need no sign: their leading digit is "-".

Write two Python functions:
`to_bt(n: int) -> str` returns the balanced-ternary string of any integer n (negative, zero or positive, arbitrarily large) with no leading "0" digit; 0 itself is "0".
`from_bt(s: str) -> int` returns the integer that a balanced-ternary string stands for. It accepts leading "0" digits (from_bt("00+-") == 2) and raises ValueError if s is empty or contains any character other than "-", "0" and "+"."""

REFERENCE = '''
def to_bt(n):
    if n == 0:
        return "0"
    digits = []
    while n != 0:
        r = n % 3
        if r == 0:
            digits.append("0")
        elif r == 1:
            digits.append("+")
            n -= 1
        else:
            digits.append("-")
            n += 1
        n //= 3
    return "".join(reversed(digits))


def from_bt(s):
    if not s:
        raise ValueError("empty")
    value = 0
    for ch in s:
        if ch == "+":
            d = 1
        elif ch == "-":
            d = -1
        elif ch == "0":
            d = 0
        else:
            raise ValueError("bad digit %r" % ch)
        value = value * 3 + d
    return value
'''

_GOOD_FROM = '''
def from_bt(s):
    if not s:
        raise ValueError("empty")
    value = 0
    for ch in s:
        if ch not in "+-0":
            raise ValueError("bad digit")
        value = value * 3 + {"+": 1, "-": -1, "0": 0}[ch]
    return value
'''

_LOOP = '''
    digits = []
    while n != 0:
        r = n % 3
        if r == 0:
            digits.append("0")
        elif r == 1:
            digits.append("+")
            n -= 1
        else:
            digits.append("-")
            n += 1
        n = NEXT
    return "".join(reversed(digits))
'''

MUTANTS = [
    # float division loses digits of large numbers
    '''
def to_bt(n):
    if n == 0:
        return "0"
''' + _LOOP.replace("NEXT", "int(n / 3)") + _GOOD_FROM,
    # 0 gives the empty string
    '''
def to_bt(n):
''' + _LOOP.replace("NEXT", "n // 3") + _GOOD_FROM,
    # a minus sign in front, as in binary
    '''
def to_bt(n):
    if n == 0:
        return "0"
    if n < 0:
        return "-" + to_bt(-n)
''' + _LOOP.replace("NEXT", "n // 3") + _GOOD_FROM,
    # from_bt takes unknown characters for 0 and "" for 0
    '''
def to_bt(n):
    if n == 0:
        return "0"
''' + _LOOP.replace("NEXT", "n // 3") + '''

def from_bt(s):
    value = 0
    for ch in s:
        value = value * 3 + {"+": 1, "-": -1}.get(ch, 0)
    return value
''',
]


def check(ns):
    to_bt, from_bt = ns["to_bt"], ns["from_bt"]
    known = [(0, "0"), (1, "+"), (-1, "-"), (2, "+-"), (-2, "-+"), (3, "+0"), (4, "++"), (5, "+--"), (8, "+0-"), (-5, "-++"),
             (9, "+00"), (13, "+++"), (-13, "---"), (14, "+---"), (-14, "-+++"), (40, "++++"), (100, "++-0+")]
    for n, s in known:
        got = to_bt(n)
        assert got == s, "to_bt(%d) must be %r, not %r" % (n, s, got)
        got = from_bt(s)
        assert got == n, "from_bt(%r) must be %d, not %r" % (s, n, got)
    for s, n in [("000", 0), ("00+-", 2), ("-0", -3), ("0-", -1), ("0+00", 9)]:
        got = from_bt(s)
        assert got == n, "from_bt(%r) must be %d, not %r" % (s, n, got)
    for n in range(-500, 501):
        s = to_bt(n)
        assert isinstance(s, str) and s and set(s) <= set("+-0"), "to_bt(%d) = %r has other characters" % (n, s)
        assert s == "0" or s[0] != "0", "to_bt(%d) = %r has a leading 0" % (n, s)
        assert from_bt(s) == n, "from_bt(to_bt(%d)) must be %d" % (n, n)
    p = 3 ** 45
    assert to_bt(p) == "+" + "0" * 45, "to_bt(3**45)"
    assert to_bt(-p) == "-" + "0" * 45, "to_bt(-3**45)"
    assert to_bt((p - 1) // 2) == "+" * 45, "to_bt((3**45 - 1) // 2)"
    assert to_bt(-(p - 1) // 2) == "-" * 45, "to_bt(-(3**45 - 1) // 2)"
    assert from_bt("+" * 45) == (p - 1) // 2
    for n in (10 ** 30 + 12345, -(10 ** 30 + 12345), 2 ** 100 - 1, -(2 ** 100)):
        s = to_bt(n)
        assert s[0] != "0" and from_bt(s) == n, "to_bt and from_bt of %d" % n
    for bad in ["", "1", "+ -", "+-a", "++\n", " ", "-+-2", "+-_0"]:
        try:
            from_bt(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("from_bt(%r) must raise ValueError" % bad)
