The user report highlights two distinct bugs in the provided Python module.

**Bug 1: Closure Issue in `make_rules`**
The function `make_rules` creates a list of lambda functions inside a loop. In Python, closures capture variables by reference, not by value. The lambda functions `lambda quantity: percent if quantity >= min_quantity else 0` refer to the loop variables `min_quantity` and `percent`. By the time any of these lambdas are called, the loop has finished, and `min_quantity` and `percent` hold the values from the *last* iteration of the loop.
- With `tiers = [(10, 5), (50, 10), (100, 15)]`, the last iteration sets `min_quantity = 100` and `percent = 15`.
- Consequently, every rule checks `if quantity >= 100` and returns `15` if true, else `0`.
- For an order of 60 units, `60 >= 100` is False, so all rules return 0. Hence, no discount is applied.

**Fix:** Capture the current values of `min_quantity` and `percent` at the time of lambda creation. This can be done by using default arguments in the lambda definition: `lambda quantity, min_quantity=min_quantity, percent=percent: ...`.

**Bug 2: Integer Division Rounding in `line_total`**
The docstring states: "gross * (100 - percent) / 100 rounded to the nearest cent, halves rounded up".
The current implementation calculates the discount as `gross * best_discount(rules, quantity) // 100` and subtracts it from `gross`.
Let's analyze the example: 3 units at 333 cents with 10% off.
- Gross = $3 \times 333 = 999$ cents.
- Discount percent = 10.
- Discount amount = $999 \times 10 / 100 = 99.9$ cents.
- The docstring says "halves rounded up" for rounding to the nearest cent. This implies standard rounding (round half up).
- The final price should be $999 - 99.9 = 899.1$, which rounds to 899.
- The current code uses integer division `//`: `999 * 10 // 100 = 9990 // 100 = 99`.
- Result: $999 - 99 = 900$. This is incorrect because it truncates the discount instead of rounding it properly.

To implement "round to nearest cent, halves rounded up" for the final price, we can calculate the final price directly using floating point arithmetic and then round it, or use integer arithmetic with proper rounding logic.
The formula is: $\text{price} = \text{gross} \times \frac{100 - \text{percent}}{100}$.
Rounding to the nearest integer with halves rounded up is equivalent to `floor(value + 0.5)`.
So, `price = int(gross * (100 - percent) / 100 + 0.5)`.

Alternatively, using integer arithmetic to avoid floating point issues:
$\text{price} = \lfloor \frac{\text{gross} \times (100 - \text{percent}) + 50}{100} \rfloor$
This formula adds 50 before dividing by 100, which effectively rounds to the nearest integer, with halves rounding up (since adding 50 pushes 0.5 to 1.0, etc.).

Let's verify with the example:
Gross = 999, Percent = 10.
Numerator = $999 \times (100 - 10) + 50 = 999 \times 90 + 50 = 89910 + 50 = 89960$.
Price = $89960 // 100 = 899$. Correct.

Let's verify another case: 100 units at 100 cents, 50% off.
Gross = 10000, Percent = 50.
Numerator = $10000 \times 50 + 50 = 500000 + 50 = 500050$.
Price = $500050 // 100 = 5000$.
Exact value: $10000 \times 0.5 = 5000$. Correct.

Let's verify a case where it rounds up: 1 unit at 100 cents, 1% off.
Gross = 100, Percent = 1.
Exact value: $100 \times 0.99 = 99$.
Numerator = $100 \times 99 + 50 = 9900 + 50 = 9950$.
Price = $9950 // 100 = 99$. Correct.

Let's verify a case where it rounds up from .5: 1 unit at 100 cents, 25% off.
Exact value: $100 \times 0.75 = 75$.
Numerator = $100 \times 75 + 50 = 7500 + 50 = 7550$.
Price = $7550 // 100 = 75$. Correct.

Let's verify a case where it rounds up from .5 in the other direction: 1 unit at 100 cents, 75% off.
Exact value: $100 \times 0.25 = 25$.
Numerator = $100 \times 25 + 50 = 2500 + 50 = 2550$.
Price = $2550 // 100 = 25$. Correct.

Wait, the docstring says "halves rounded up".
Standard rounding: 0.5 rounds to 1.
My formula `floor(x + 0.5)` does exactly that.
The integer equivalent `floor((numerator + 50) / 100)` is correct for rounding to nearest cent with halves up.

So the fix for `line_total` is to replace the discount calculation with the direct price calculation using this rounding logic.

Here is the corrected module:

```python
def make_rules(tiers):
    """One discount rule per tier, in the order of `tiers`, a list of (min_quantity, percent)
    pairs (percent an int from 0 to 100). A rule is a function: rule(quantity) returns its
    tier's percent when quantity >= min_quantity, else 0."""
    rules = []
    for min_quantity, percent in tiers:
        rules.append(lambda quantity, min_quantity=min_quantity, percent=percent: percent if quantity >= min_quantity else 0)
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
    percent = best_discount(rules, quantity)
    # Calculate price directly with rounding: floor(gross * (100 - percent) / 100 + 0.5)
    # Using integer arithmetic: floor((gross * (100 - percent) + 50) / 100)
    return (gross * (100 - percent) + 50) // 100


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
    return min(above) if above else