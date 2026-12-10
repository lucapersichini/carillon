ID = "t18-rational-repeating"
TIER = 2
ENTRY = ["Rational"]
PROMPT = """Write a Python class `Rational` for exact fractions, without using the fractions or decimal modules.

- `Rational(num: int, den: int = 1)` raises ZeroDivisionError if den == 0. The value is always kept in lowest terms with a positive denominator, in the int attributes `num` and `den`: Rational(6, -4) has num == -3 and den == 2, and zero is num == 0, den == 1.
- `+`, `-`, `*` and `/` work between two Rationals and between a Rational and an int on either side (Rational(1, 2) + 1 and 1 - Rational(1, 3) both work), and return a new Rational. Dividing by a zero value raises ZeroDivisionError. With an operand of any other type (float, str, ...) these operators raise TypeError.
- `==` compares by value with Rationals and ints (Rational(4, 2) == 2 and 2 == Rational(4, 2) are True), and `<`, `<=`, `>`, `>=` compare exactly (no floats; numerators and denominators may be huge) between Rationals and ints, on either side.
- `str(r)` is "num/den", or just "num" when den is 1: str(Rational(-6, 4)) == "-3/2", str(Rational(8, 4)) == "2".
- `r.decimal() -> str` returns the exact decimal expansion, with the repeating block (if any) in parentheses, using the shortest non-repeating part and the shortest repeating block: "0.25" for 1/4, "0.(3)" for 1/3, "0.1(6)" for 1/6, "3.(142857)" for 22/7, "1.0(45)" for 23/22, "-2" for -2, "0" for 0. A negative value is "-" followed by the expansion of its absolute value: "-0.58(3)" for -7/12."""

REFERENCE = '''
from math import gcd


class Rational:
    def __init__(self, num, den=1):
        if den == 0:
            raise ZeroDivisionError("zero denominator")
        if den < 0:
            num, den = -num, -den
        g = gcd(num, den)
        self.num = num // g
        self.den = den // g

    @staticmethod
    def _of(x):
        if isinstance(x, Rational):
            return x
        if isinstance(x, int):
            return Rational(x)
        return None

    def __add__(self, other):
        o = self._of(other)
        if o is None:
            return NotImplemented
        return Rational(self.num * o.den + o.num * self.den, self.den * o.den)

    __radd__ = __add__

    def __sub__(self, other):
        o = self._of(other)
        if o is None:
            return NotImplemented
        return Rational(self.num * o.den - o.num * self.den, self.den * o.den)

    def __rsub__(self, other):
        o = self._of(other)
        if o is None:
            return NotImplemented
        return o - self

    def __mul__(self, other):
        o = self._of(other)
        if o is None:
            return NotImplemented
        return Rational(self.num * o.num, self.den * o.den)

    __rmul__ = __mul__

    def __truediv__(self, other):
        o = self._of(other)
        if o is None:
            return NotImplemented
        if o.num == 0:
            raise ZeroDivisionError("division by zero")
        return Rational(self.num * o.den, self.den * o.num)

    def __rtruediv__(self, other):
        o = self._of(other)
        if o is None:
            return NotImplemented
        return o / self

    def _cmp(self, other):
        o = self._of(other)
        if o is None:
            return None
        return self.num * o.den - o.num * self.den

    def __eq__(self, other):
        d = self._cmp(other)
        return NotImplemented if d is None else d == 0

    def __hash__(self):
        return hash((self.num, self.den))

    def __lt__(self, other):
        d = self._cmp(other)
        return NotImplemented if d is None else d < 0

    def __le__(self, other):
        d = self._cmp(other)
        return NotImplemented if d is None else d <= 0

    def __gt__(self, other):
        d = self._cmp(other)
        return NotImplemented if d is None else d > 0

    def __ge__(self, other):
        d = self._cmp(other)
        return NotImplemented if d is None else d >= 0

    def __str__(self):
        return str(self.num) if self.den == 1 else "%d/%d" % (self.num, self.den)

    def __repr__(self):
        return "Rational(%d, %d)" % (self.num, self.den)

    def decimal(self):
        sign = "-" if self.num < 0 else ""
        q, r = divmod(abs(self.num), self.den)
        if r == 0:
            return sign + str(q)
        digits, seen = [], {}
        while r and r not in seen:
            seen[r] = len(digits)
            r *= 10
            digits.append(str(r // self.den))
            r %= self.den
        head = sign + str(q) + "."
        if r == 0:
            return head + "".join(digits)
        k = seen[r]
        return head + "".join(digits[:k]) + "(" + "".join(digits[k:]) + ")"
'''

MUTANTS = [
    # the sign is not moved to the numerator
    REFERENCE.replace("        if den < 0:\n            num, den = -num, -den\n", ""),
    # reflected subtraction in the wrong order
    REFERENCE.replace('''    def __rsub__(self, other):
        o = self._of(other)
        if o is None:
            return NotImplemented
        return o - self''', '''    __rsub__ = __sub__'''),
    # floor division of a negative numerator in decimal()
    REFERENCE.replace('''        sign = "-" if self.num < 0 else ""
        q, r = divmod(abs(self.num), self.den)''', '''        sign = ""
        q, r = divmod(self.num, self.den)'''),
    # comparisons through floats
    REFERENCE.replace('''    def __lt__(self, other):
        d = self._cmp(other)
        return NotImplemented if d is None else d < 0''', '''    def __lt__(self, other):
        o = self._of(other)
        if o is None:
            return NotImplemented
        return self.num / self.den < o.num / o.den''').replace('''    def __gt__(self, other):
        d = self._cmp(other)
        return NotImplemented if d is None else d > 0''', '''    def __gt__(self, other):
        o = self._of(other)
        if o is None:
            return NotImplemented
        return self.num / self.den > o.num / o.den'''),
    # the repeating block is found by its digits, not by the remainders
    REFERENCE.replace('''        digits, seen = [], {}
        while r and r not in seen:
            seen[r] = len(digits)
            r *= 10
            digits.append(str(r // self.den))
            r %= self.den
        head = sign + str(q) + "."
        if r == 0:
            return head + "".join(digits)
        k = seen[r]
        return head + "".join(digits[:k]) + "(" + "".join(digits[k:]) + ")"''', '''        digits, seen = [], {}
        while r:
            r *= 10
            d = str(r // self.den)
            r %= self.den
            if d in seen:
                k = seen[d]
                return sign + str(q) + "." + "".join(digits[:k]) + "(" + "".join(digits[k:]) + ")"
            seen[d] = len(digits)
            digits.append(d)
        return sign + str(q) + "." + "".join(digits)'''),
    # floats are accepted as operands
    REFERENCE.replace('''        if isinstance(x, int):
            return Rational(x)
        return None''', '''        if isinstance(x, int):
            return Rational(x)
        if isinstance(x, float):
            n, d = x.as_integer_ratio()
            return Rational(n, d)
        return None'''),
]


def check(ns):
    import itertools
    from math import gcd

    R = ns["Rational"]

    def same(r, num, den):
        return isinstance(r, R) and r.num == num and r.den == den

    assert same(R(6, -4), -3, 2) and same(R(-6, -4), 3, 2) and same(R(0, -5), 0, 1) and same(R(7), 7, 1) and same(R(0), 0, 1)
    assert same(R(10, 5), 2, 1) and same(R(-12, 18), -2, 3)
    for args in [(1, 0), (0, 0)]:
        try:
            R(*args)
        except ZeroDivisionError:
            pass
        else:
            raise AssertionError("Rational%r must raise ZeroDivisionError" % (args,))
    assert str(R(-6, 4)) == "-3/2" and str(R(8, 4)) == "2" and str(R(0, 3)) == "0" and str(R(3, -9)) == "-1/3"

    a, b = R(1, 2), R(1, 3)
    assert same(a + b, 5, 6) and same(a - b, 1, 6) and same(b - a, -1, 6) and same(a * b, 1, 6) and same(a / b, 3, 2)
    assert same(a + 1, 3, 2) and same(1 + a, 3, 2) and same(a - 1, -1, 2) and same(1 - b, 2, 3)
    assert same(a * 4, 2, 1) and same(4 * a, 2, 1) and same(a / 2, 1, 4) and same(2 / a, 4, 1) and same(3 / R(-6, 5), -5, 2)
    assert same(R(-3, 4) * R(-4, 3), 1, 1) and same(R(1, 6) + R(1, 3), 1, 2) and same(R(1, 2) - R(1, 2), 0, 1)
    x = R(2, 3)
    y = x + 1
    assert same(x, 2, 3) and same(y, 5, 3), "operators return new objects"
    for fn in (lambda: a / 0, lambda: a / R(0, 7), lambda: 1 / R(0), lambda: R(0) / R(0)):
        try:
            fn()
        except ZeroDivisionError:
            pass
        else:
            raise AssertionError("division by zero must raise ZeroDivisionError")
    for fn in (lambda: a + 0.5, lambda: 0.5 + a, lambda: a - 0.25, lambda: 0.25 - a, lambda: a * 2.0, lambda: 2.0 * a,
               lambda: a / 2.0, lambda: 2.0 / a, lambda: a + "1", lambda: "1" + a, lambda: a * None):
        try:
            fn()
        except TypeError:
            pass
        else:
            raise AssertionError("an operand that is not int or Rational must raise TypeError")

    assert R(4, 2) == 2 and 2 == R(4, 2) and R(1, 2) == R(2, 4) and not (R(1, 2) == R(1, 3)) and R(1, 2) != R(1, 3)
    assert R(0) == 0 and R(-3, -1) == 3 and R(1, 2) != 0
    assert R(1, 3) < R(1, 2) and R(1, 2) > R(1, 3) and R(1, 2) <= R(2, 4) and R(1, 2) >= R(2, 4)
    assert R(1, 2) < 1 and 1 > R(1, 2) and R(-1, 2) < 0 and 0 > R(-1, 2) and R(5, 2) >= 2 and 2 <= R(5, 2) and not (R(5, 2) < 2)
    big = 10 ** 30
    assert R(big + 1, big) > 1 and 1 < R(big + 1, big) and not (R(big + 1, big) <= 1)
    assert R(big, big + 1) < 1 and 1 > R(big, big + 1)
    assert R(big + 1, big) > R(big + 2, big + 1) and R(big + 2, big + 1) < R(big + 1, big)
    assert R(-big - 1, big) < -1 and R(-big - 1, big) != -1

    decimals = [
        (R(1, 4), "0.25"), (R(1, 3), "0.(3)"), (R(1, 6), "0.1(6)"), (R(22, 7), "3.(142857)"), (R(23, 22), "1.0(45)"),
        (R(-2), "-2"), (R(0), "0"), (R(-7, 12), "-0.58(3)"), (R(1, 7), "0.(142857)"), (R(1, 2), "0.5"), (R(-1, 2), "-0.5"),
        (R(5, 4), "1.25"), (R(1, 11), "0.(09)"), (R(1, 12), "0.08(3)"), (R(1, 81), "0.(012345679)"), (R(1, 1000), "0.001"),
        (R(-1, 3), "-0.(3)"), (R(100, 3), "33.(3)"), (R(-7, 2), "-3.5"), (R(3, 28), "0.10(714285)"), (R(1, 990), "0.0(01)"),
        (R(13, 7), "1.(857142)"), (R(10, 1), "10"), (R(1, 9), "0.(1)"), (R(611, 4950), "0.12(34)"),
    ]
    for r, want in decimals:
        got = r.decimal()
        assert got == want, "decimal of %d/%d gave %r, expected %r" % (r.num, r.den, got, want)

    # every small fraction: the expansion read back gives the same value, with the shortest blocks
    def value_of(text):
        neg = text.startswith("-")
        text = text.lstrip("-")
        if "." not in text:
            whole, frac, rep = text, "", ""
        else:
            whole, rest = text.split(".")
            frac, _, rep = rest.partition("(")
            rep = rep.rstrip(")")
        num = int(whole + frac)
        den = 10 ** len(frac)
        if rep:
            num = num * (10 ** len(rep) - 1) + int(rep)
            den = den * (10 ** len(rep) - 1)
        g = gcd(num, den)
        return (-num if neg else num) // g, den // g

    for n, d in itertools.product(range(-40, 41), range(1, 41)):
        text = R(n, d).decimal()
        g = gcd(n, d)
        assert value_of(text) == (n // g, d // g), "decimal of %d/%d gave %r" % (n, d, text)
        if "(" in text:
            frac = text.split(".")[1]
            head, rep = frac.split("(")
            rep = rep[:-1]
            assert not (head and head[-1] == rep[-1]), "%d/%d: %r has a longer non-repeating part than needed" % (n, d, text)
            assert not any(len(rep) % k == 0 and rep == rep[:k] * (len(rep) // k) for k in range(1, len(rep))), "%d/%d: %r repeats a shorter block" % (n, d, text)
