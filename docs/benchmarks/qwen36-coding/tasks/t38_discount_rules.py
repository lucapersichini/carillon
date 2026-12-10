ID = "t38-discount-rules"
TIER = 4
ENTRY = ["make_rules", "best_discount", "line_total", "order_total", "savings", "next_tier"]

BUGGY = '''
def make_rules(tiers):
    """One discount rule per tier, in the order of `tiers`, a list of (min_quantity, percent)
    pairs (percent an int from 0 to 100). A rule is a function: rule(quantity) returns its
    tier's percent when quantity >= min_quantity, else 0."""
    rules = []
    for min_quantity, percent in tiers:
        rules.append(lambda quantity: percent if quantity >= min_quantity else 0)
    return rules


def best_discount(rules, quantity):
    """The largest percent that any of the rules gives for `quantity` (0 when none applies)."""
    best = 0
    for rule in rules:
        best = max(best, rule(quantity))
    return best


def line_total(unit_cents, quantity, rules):
    """The price in integer cents of `quantity` units at `unit_cents` each, after the best
    discount of the rules: gross * (100 - percent) / 100 rounded to the nearest cent, halves
    rounded up (3 units at 333 cents with 10 % off cost 899, since 899.1 rounds to 899)."""
    gross = unit_cents * quantity
    discount = gross * best_discount(rules, quantity) // 100
    return gross - discount


def order_total(lines, rules):
    """The sum of line_total over `lines`, a list of (unit_cents, quantity) pairs."""
    return sum(line_total(unit_cents, quantity, rules) for unit_cents, quantity in lines)


def savings(unit_cents, quantity, rules):
    """How many cents the discount saves on one line: the gross price minus line_total."""
    return unit_cents * quantity - line_total(unit_cents, quantity, rules)


def next_tier(tiers, quantity):
    """The smallest min_quantity of `tiers` that is above `quantity` (the quantity that unlocks
    a further tier), or None when no tier is above it."""
    above = [min_quantity for min_quantity, _ in tiers if min_quantity > quantity]
    return min(above) if above else None
'''

REPORT = ("With the tiers [(10, 5), (50, 10), (100, 15)], an order of 60 units gets no discount at all, "
          "although 10 % applies from 50 units. Also some prices come out a cent too high: 3 units at "
          "333 cents with 10 % off should cost 899 cents, but line_total says 900.")

PROMPT = ("This Python module has a bug report against it.\n\n```python\n" + BUGGY.strip("\n") + "\n```\n\n"
          "Report from a user: " + REPORT + "\n\n"
          "Find and fix the bug(s). Reply with the complete corrected module in one Python code block, "
          "keeping every name and signature.")


def _edit(source, *changes):
    for old, new in changes:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    return source


LAMBDA_OLD = "lambda quantity: percent if quantity >= min_quantity else 0"
CLOSURE = (LAMBDA_OLD, "lambda quantity, min_quantity=min_quantity, percent=percent: "
                       "percent if quantity >= min_quantity else 0")
ROUND_OLD = ("    discount = gross * best_discount(rules, quantity) // 100\n"
             "    return gross - discount\n")
ROUND = (ROUND_OLD, "    return (gross * (100 - best_discount(rules, quantity)) + 50) // 100\n")

REFERENCE = _edit(BUGGY, CLOSURE, ROUND)

MUTANTS = [
    BUGGY,
    # only the closure fixed
    _edit(BUGGY, CLOSURE),
    # only the rounding fixed
    _edit(BUGGY, ROUND),
    # only the percent bound at definition: every rule still uses the last threshold
    _edit(BUGGY, (LAMBDA_OLD, "lambda quantity, percent=percent: percent if quantity >= min_quantity else 0"), ROUND),
    # round() on a float: halves go to the even cent
    _edit(BUGGY, CLOSURE, (ROUND_OLD, "    return round(gross * (100 - best_discount(rules, quantity)) / 100)\n")),
]


def check(ns):
    make_rules, best_discount = ns["make_rules"], ns["best_discount"]
    line_total, order_total = ns["line_total"], ns["order_total"]
    rules = make_rules([(10, 5), (50, 10), (100, 15)])
    assert len(rules) == 3
    assert [r(1) for r in rules] == [0, 0, 0]
    assert [r(10) for r in rules] == [5, 0, 0], "each rule keeps its own tier"
    assert [r(60) for r in rules] == [5, 10, 0]
    assert [r(100) for r in rules] == [5, 10, 15]
    assert best_discount(rules, 9) == 0 and best_discount(rules, 10) == 5
    assert best_discount(rules, 60) == 10 and best_discount(rules, 99) == 10 and best_discount(rules, 250) == 15
    assert best_discount([], 50) == 0
    assert best_discount(make_rules([(100, 15), (1, 2)]), 5) == 2
    ten = make_rules([(1, 10)])
    assert line_total(333, 3, ten) == 899, "899.1 rounds to 899"
    assert line_total(16, 1, ten) == 14, "14.4 rounds to 14"
    assert line_total(5, 1, ten) == 5, "4.5 rounds up to 5"
    assert line_total(25, 1, ten) == 23, "22.5 rounds up to 23"
    assert line_total(15, 1, ten) == 14
    assert line_total(1, 7, make_rules([(1, 15)])) == 6
    assert line_total(250, 4, []) == 1000
    assert line_total(199, 60, rules) == 10746
    assert line_total(199, 9, rules) == 1791
    assert line_total(0, 5, rules) == 0 and line_total(500, 0, rules) == 0
    assert line_total(999, 3, make_rules([(1, 100)])) == 0
    assert order_total([(333, 3), (16, 1), (250, 4)], ten) == 899 + 14 + 900
    assert order_total([], rules) == 0
    savings, next_tier = ns["savings"], ns["next_tier"]
    assert savings(333, 3, ten) == 100 and savings(16, 1, ten) == 2 and savings(199, 9, rules) == 0
    assert savings(199, 60, rules) == 1194
    tiers = [(10, 5), (50, 10), (100, 15)]
    assert next_tier(tiers, 0) == 10 and next_tier(tiers, 10) == 50 and next_tier(tiers, 60) == 100
    assert next_tier(tiers, 100) is None and next_tier([], 3) is None
    assert next_tier([(100, 15), (20, 3)], 5) == 20
