```python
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
    # Sort by lost fraction descending, then by index ascending (so earlier indices come first when fractions are equal)
    order = sorted(range(len(weights)), key=lambda i: (-lost[i], i))
    for i in order[:missing]:
        shares[i] += 1
    return shares


def split_evenly(total, people):
    """split_cents(total, [1] * people): equal shares, the extra cents going to the first people."""
    return split_cents(total, [1] * people)


def format_cents(cents):
    """Formats an int amount of cents as units with two decimals: 1234 -> "12.34",
    5 -> "0.05", 0 -> "0.00", -5 -> "-0.05", -1234 -> "-12.34"."""
    if cents < 0:
        return "-" + format_cents(-cents)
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
```