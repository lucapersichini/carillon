ID = "t19-negative-base"
TIER = 2
ENTRY = ["to_base", "from_base"]
PROMPT = """Write two Python functions that write integers in a base from 2 to 36 or from -36 to -2.

`to_base(n: int, base: int) -> str` returns the digits of n in that base, most significant first, using "0"-"9" and then lowercase "a"-"z" for the digit values 10 to 35, with no leading zeros; zero is "0". The value of a digit string is the sum of digit * base**position, where position 0 is the rightmost digit.
- In a positive base, a negative n is written as "-" followed by the digits of -n: to_base(-255, 16) == "-ff".
- In a negative base every integer, negative or not, is written without any sign, using only digits from 0 to |base| - 1: to_base(-3, -2) == "1101" (-8 + 4 + 1), to_base(2, -2) == "110", to_base(10, -10) == "190".

`from_base(text: str, base: int) -> int` is the inverse: it reads a digit string in that base, accepting digits in lowercase or uppercase and leading zeros; a single leading "-" is allowed only in a positive base. from_base("1101", -2) == -3, from_base("-FF", 16) == -255, from_base("007", 8) == 7.

Both functions raise ValueError if base is not in 2..36 or -36..-2. from_base raises ValueError for an empty string, a lone "-", a "-" in a negative base, and any character that is not a digit of the base (including spaces, "+", and digits too large for the base, such as "2" in base -2)."""

REFERENCE = '''
DIGITS = "0123456789abcdefghijklmnopqrstuvwxyz"


def _check_base(base):
    if not (2 <= abs(base) <= 36):
        raise ValueError("base must be in 2..36 or -36..-2")


def to_base(n, base):
    _check_base(base)
    if n == 0:
        return "0"
    sign = ""
    if base > 0 and n < 0:
        sign, n = "-", -n
    out = []
    while n != 0:
        n, r = divmod(n, base)
        if r < 0:
            r -= base
            n += 1
        out.append(DIGITS[r])
    return sign + "".join(reversed(out))


def from_base(text, base):
    _check_base(base)
    negative = False
    if text.startswith("-"):
        if base < 0:
            raise ValueError("no sign in a negative base")
        negative, text = True, text[1:]
    if not text:
        raise ValueError("no digits")
    value = 0
    for ch in text.lower():
        d = DIGITS.find(ch)
        if d < 0 or d >= abs(base):
            raise ValueError("bad digit %r" % ch)
        value = value * base + d
    return -value if negative else value
'''

MUTANTS = [
    # the quotient is not corrected after fixing a negative remainder
    REFERENCE.replace("            r -= base\n            n += 1\n", "            r -= base\n"),
    # zero gives an empty string
    REFERENCE.replace('    if n == 0:\n        return "0"\n', ""),
    # digits are only checked against 36, not against the base
    REFERENCE.replace("if d < 0 or d >= abs(base):", "if d < 0:"),
    # a minus sign is accepted in a negative base
    REFERENCE.replace('''        if base < 0:
            raise ValueError("no sign in a negative base")
''', ""),
    # negative numbers in a negative base also get a sign
    REFERENCE.replace("    if base > 0 and n < 0:", "    if n < 0:"),
    # uppercase digits are rejected
    REFERENCE.replace("for ch in text.lower():", "for ch in text:"),
]


def check(ns):
    to_base, from_base = ns["to_base"], ns["from_base"]
    digits = "0123456789abcdefghijklmnopqrstuvwxyz"

    def value(text, base):
        return sum(digits.index(c) * base ** i for i, c in enumerate(reversed(text)))

    assert to_base(-255, 16) == "-ff" and to_base(255, 16) == "ff"
    assert to_base(-3, -2) == "1101" and to_base(2, -2) == "110" and to_base(10, -10) == "190"
    assert to_base(0, 2) == "0" and to_base(0, -2) == "0" and to_base(0, 36) == "0" and to_base(0, -36) == "0"
    assert to_base(1, -2) == "1" and to_base(-1, -2) == "11" and to_base(-1, -10) == "19"
    assert to_base(35, 36) == "z" and to_base(36, 36) == "10" and to_base(-35, 36) == "-z"
    assert to_base(5, 2) == "101" and to_base(-5, 2) == "-101"
    assert from_base("1101", -2) == -3 and from_base("-FF", 16) == -255 and from_base("007", 8) == 7
    assert from_base("0", -7) == 0 and from_base("000", 3) == 0 and from_base("-0", 10) == 0
    assert from_base("Zz", 36) == 1295 and from_base("190", -10) == 10

    bases = [2, 3, 5, 8, 10, 16, 36, -2, -3, -5, -8, -10, -16, -36]
    for base in bases:
        for n in list(range(-300, 301)) + [10 ** 30, -(10 ** 30), 2 ** 64 + 1, -(3 ** 40)]:
            s = to_base(n, base)
            assert isinstance(s, str) and s, "to_base(%d, %d) gave %r" % (n, base, s)
            body = s
            if base > 0:
                assert (s.startswith("-")) == (n < 0), "to_base(%d, %d) = %r: sign" % (n, base, s)
                body = s.lstrip("-")
                assert s.count("-") <= 1
                if n != 0:
                    assert int(s, base) == n, "to_base(%d, %d) = %r" % (n, base, s)
            assert all(c in digits[:abs(base)] for c in body), "to_base(%d, %d) = %r uses bad digits" % (n, base, s)
            assert body == "0" or not body.startswith("0"), "to_base(%d, %d) = %r has leading zeros" % (n, base, s)
            assert (value(body, base) if base < 0 else int(s, base)) == n, "to_base(%d, %d) = %r has the wrong value" % (n, base, s)
            assert from_base(s, base) == n, "from_base(%r, %d) != %d" % (s, base, n)
            assert from_base(s.upper(), base) == n
            assert from_base("00" + body, base) == (n if base < 0 or n >= 0 else -n)

    for base in [0, 1, -1, 37, -37, 100]:
        for fn, arg in ((to_base, 5), (from_base, "1")):
            try:
                fn(arg, base)
            except ValueError:
                pass
            else:
                raise AssertionError("%s with base %d must raise ValueError" % (fn.__name__, base))

    bad = [("", 10), ("", -2), ("-", 10), ("-", -10), ("-1", -2), ("-11", -10), ("2", -2), ("2", 2), ("12", -2), ("a", 10), ("g", 16), ("G", -16),
           ("1 0", 10), (" 10", 10), ("+5", 10), ("--5", 10), ("1-0", 10), ("1.5", 10), ("z", 35), ("Z", -35), ("_", 36)]
    for text, base in bad:
        try:
            from_base(text, base)
        except ValueError:
            pass
        else:
            raise AssertionError("from_base(%r, %d) must raise ValueError" % (text, base))
