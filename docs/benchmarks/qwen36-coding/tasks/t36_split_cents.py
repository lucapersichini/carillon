ID = "t36-split-cents"
TIER = 4
ENTRY = ["split_cents", "split_evenly", "format_cents", "parse_cents", "receipt"]

BUGGY = '''
def split_cents(total, weights):
    """Splits `total` cents (an int >= 0) into one integer share per weight, proportional to the
    weights (ints >= 0 with a positive sum); ValueError for any other input.

    Every share is first its exact proportional amount rounded down; the cents still missing are
    then handed out one each to the shares that lost the largest fractions in that rounding. When
    fractions are equal, the share listed earlier gets its cent first. The shares always add up
    to `total`."""
    weight_sum = sum(weights)
    if total < 0 or weight_sum <= 0 or any(w < 0 for w in weights):
        raise ValueError("bad split")
    shares = [total * w // weight_sum for w in weights]
    lost = [total * w % weight_sum for w in weights]
    missing = total - sum(shares)
    order = sorted(range(len(weights)), key=lambda i: (lost[i], i), reverse=True)
    for i in order[:missing]:
        shares[i] += 1
    return shares


def split_evenly(total, people):
    """split_cents(total, [1] * people): equal shares, the extra cents going to the first people."""
    return split_cents(total, [1] * people)


def format_cents(cents):
    """Formats an int amount of cents as units with two decimals: 1234 -> "12.34",
    5 -> "0.05", 0 -> "0.00", -5 -> "-0.05", -1234 -> "-12.34"."""
    return "%d.%02d" % (cents // 100, cents % 100)


def parse_cents(text):
    """The inverse of format_cents: "12.34" -> 1234, "-0.05" -> -5. Accepts exactly an optional
    "-", one or more digits, ".", and two digits; ValueError for anything else."""
    sign = 1
    if text.startswith("-"):
        sign, text = -1, text[1:]
    whole, dot, fraction = text.partition(".")
    if not dot or not whole.isdigit() or len(fraction) != 2 or not fraction.isdigit():
        raise ValueError("not an amount: %r" % text)
    return sign * (int(whole) * 100 + int(fraction))


def receipt(names, shares):
    """One line per person, "name: amount", the amount written as format_cents writes it."""
    return ["%s: %s" % (name, format_cents(share)) for name, share in zip(names, shares)]
'''

REPORT = ('Splitting 100 cents equally among three people gives [33, 33, 34], but our rule says the first '
          'person gets the extra cent. And a refund of 5 cents is printed as "-1.95".')

PROMPT = ("This Python module has a bug report against it.\n\n```python\n" + BUGGY.strip("\n") + "\n```\n\n"
          "Report from a user: " + REPORT + "\n\n"
          "Find and fix the bug(s). Reply with the complete corrected module in one Python code block, "
          "keeping every name and signature.")


def _edit(source, *changes):
    for old, new in changes:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    return source


TIE_OLD = "key=lambda i: (lost[i], i), reverse=True)"
TIE = (TIE_OLD, "key=lambda i: (-lost[i], i))")
FORMAT_OLD = '    return "%d.%02d" % (cents // 100, cents % 100)\n'
FORMAT = (FORMAT_OLD, '    sign = "-" if cents < 0 else ""\n'
                      '    return "%s%d.%02d" % (sign, abs(cents) // 100, abs(cents) % 100)\n')

REFERENCE = _edit(BUGGY, TIE, FORMAT)

MUTANTS = [
    BUGGY,
    # only the formatting fixed
    _edit(BUGGY, FORMAT),
    # only the tie fixed
    _edit(BUGGY, TIE),
    # truncating division for the units: -5 loses its sign
    _edit(BUGGY, TIE, (FORMAT_OLD, '    return "%d.%02d" % (int(cents / 100), abs(cents) % 100)\n')),
    # reverse dropped: the cents go to the smallest fractions
    _edit(BUGGY, (TIE_OLD, "key=lambda i: (lost[i], i))"), FORMAT),
]


def check(ns):
    split_cents, format_cents, parse_cents = ns["split_cents"], ns["format_cents"], ns["parse_cents"]
    assert split_cents(100, [1, 1, 1]) == [34, 33, 33], "equal fractions: the earlier share first"
    assert split_cents(101, [1, 1, 1]) == [34, 34, 33]
    assert split_cents(10, [1, 2]) == [3, 7], "the largest fraction gets the cent"
    assert split_cents(1000, [1, 1, 2, 2]) == [167, 167, 333, 333]
    assert split_cents(1, [1, 1, 1, 1]) == [1, 0, 0, 0]
    assert split_cents(7, [2, 1, 2]) == [3, 1, 3]
    assert split_cents(0, [1, 1]) == [0, 0]
    assert split_cents(7, [0, 1]) == [0, 7]
    assert split_cents(5, [3]) == [5]
    for total in (0, 1, 2, 99, 1001, 12345):
        for weights in ([1], [1, 1, 1], [5, 0, 3], [7, 11, 13, 17]):
            assert sum(split_cents(total, weights)) == total
    for total, weights in ((10, [0, 0]), (10, []), (10, [1, -1, 2]), (-1, [1, 1])):
        try:
            split_cents(total, weights)
        except ValueError:
            pass
        else:
            raise AssertionError("ValueError expected for %r, %r" % (total, weights))
    cases = {1234: "12.34", 5: "0.05", 0: "0.00", -5: "-0.05", -1234: "-12.34", 100: "1.00",
             -100: "-1.00", -99: "-0.99", 99: "0.99", 123456: "1234.56", -101: "-1.01"}
    for cents, text in cases.items():
        assert format_cents(cents) == text, "format_cents(%d)" % cents
        assert parse_cents(text) == cents, "parse_cents(%r)" % text
    for cents in range(-250, 251, 7):
        assert parse_cents(format_cents(cents)) == cents
    for bad in ("12.3", "abc", "12", "1.234", "", "-", "--1.00", "1,00", ".50", "+1.00", " 1.00"):
        try:
            parse_cents(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("parse_cents(%r) must raise ValueError" % bad)
    split_evenly, receipt = ns["split_evenly"], ns["receipt"]
    assert split_evenly(100, 3) == [34, 33, 33] and split_evenly(5, 4) == [2, 1, 1, 1]
    assert split_evenly(6, 3) == [2, 2, 2]
    try:
        split_evenly(10, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("split_evenly(10, 0) must raise ValueError")
    assert receipt(["ann", "bob", "cy"], split_evenly(100, 3)) == ["ann: 0.34", "bob: 0.33", "cy: 0.33"]
    assert receipt(["ann", "bob"], [1234, -5]) == ["ann: 12.34", "bob: -0.05"]
    assert receipt([], []) == []
