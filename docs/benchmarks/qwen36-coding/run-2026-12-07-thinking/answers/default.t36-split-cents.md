Here's a thinking process:

1.  **Analyze the User Report:**
   - **Bug 1:** `split_cents(100, [1, 1, 1])` gives `[33, 33, 34]`, but the rule says the first person should get the extra cent. The expected output should be `[34, 33, 33]`.
   - **Bug 2:** `format_cents(-5)` prints as `"-1.95"` instead of `"-0.05"`.

2.  **Analyze Bug 1 (`split_cents`):**
   - Let's trace `split_cents(100, [1, 1, 1])`:
     - `weight_sum = 3`
     - `shares = [100 * 1 // 3, 100 * 1 // 3, 100 * 1 // 3]` -> `[33, 33, 33]`
     - `lost = [100 * 1 % 3, 100 * 1 % 3, 100 * 1 % 3]` -> `[1, 1, 1]`
     - `missing = 100 - 99 = 1`
     - `order = sorted(range(3), key=lambda i: (lost[i], i), reverse=True)`
       - `lost[i]` is 1 for all. `i` is 0, 1, 2.
       - Sorting by `(1, 0), (1, 1), (1, 2)` in reverse order gives `[(1, 2), (1, 1), (1, 0)]` -> indices `[2, 1, 0]`.
     - `order[:missing]` is `[2]`. So index 2 gets the extra cent.
     - Result: `[33, 33, 34]`.
   - The docstring says: "When fractions are equal, the share listed earlier gets its cent first."
   - The current sorting key is `(lost[i], i)` with `reverse=True`. This sorts by `lost` descending, then by `i` descending. So larger indices get priority. We want smaller indices to get priority when `lost` is equal.
   - To fix: We want to sort by `lost` descending, and `i` ascending.
   - One way: `key=lambda i: (-lost[i], i)` and remove `reverse=True`. Or keep `reverse=True` but change the key to `(-lost[i], -i)`? Wait, if we use `reverse=True`, larger values come first. We want larger `lost` first, but smaller `i` first. So we can't use a single `reverse=True` with a simple tuple unless we negate `i`.
   - Let's try: `key=lambda i: (-lost[i], i)` and `reverse=False`. Then it sorts by `-lost` ascending (so `lost` descending), and `i` ascending. That works.
   - Alternatively, keep `reverse=True` and use `key=lambda i: (-lost[i], -i)`. Wait, if `lost` is equal, `-i` descending means smaller `i` comes first. Yes.
   - Let's stick to `key=lambda i: (-lost[i], i)` with `reverse=False` for clarity, or just `key=lambda i: (lost[i], -i)` with `reverse=True`. Actually, `key=lambda i: (-lost[i], i)` is cleaner.
   - Let's verify: `lost = [1, 1, 1]`. `-lost = [-1, -1, -1]`. `i = [0, 1, 2]`. Sorted by `(-1, 0), (-1, 1), (-1, 2)` ascending -> `[0, 1, 2]`. `order[:1]` is `[0]`. Index 0 gets the cent. Correct.
   - Another option: `order = sorted(range(len(weights)), key=lambda i: (lost[i], -i), reverse=True)`? Wait, if `lost` is equal, `-i` descending means `-0 > -1 > -2`, so 0 comes first. That works too.
   - I'll use `key=lambda i: (-lost[i], i)` and remove `reverse=True`. Or just `key=lambda i: (lost[i], -i)` with `reverse=True`. Actually, the original code uses `reverse=True`. I'll change it to `key=lambda i: (-lost[i], i)` and `reverse=False` for clarity, or just `key=lambda i: (lost[i], -i)` with `reverse=True`. Let's stick to `key=lambda i: (-lost[i], i)` and `reverse=False`. Wait, the original says `reverse=True`. I'll just change the key to `key=lambda i: (-lost[i], i)` and remove `reverse=True`. Or keep `reverse=True` and change key to `key=lambda i: (-lost[i], -i)`. Actually, `key=lambda i: (lost[i], -i)` with `reverse=True` is fine. Let's just use `key=lambda i: (-lost[i], i)` and `reverse=False`. It's simpler.
   - Wait, let's look at the original: `order = sorted(range(len(weights)), key=lambda i: (lost[i], i), reverse=True)`
   - I'll change it to: `order = sorted(range(len(weights)), key=lambda i: (-lost[i], i))`
   - Let's double check. If `lost` differs, say `[2, 1, 0]`, `-lost` is `[-2, -1, 0]`. Sorted ascending: `[-2, -1, 0]` -> indices `[0, 1, 2]`. Correct.
   - So `order = sorted(range(len(weights)), key=lambda i: (-lost[i], i))` works.

3.  **Analyze Bug 2 (`format_cents`):**
   - `format_cents(-5)`:
     - `cents // 100` -> `-5 // 100` -> `-1` (Python floor division)
     - `cents % 100` -> `-5 % 100` -> `95` (Python modulo)
     - Result: `"%d.%02d" % (-1, 95)` -> `"-1.95"`
   - The docstring says: `-5 -> "-0.05"`
   - We need to handle negative numbers correctly. The standard way is to format the absolute value and prepend the sign, or use `divmod` carefully.
   - `abs_cents = abs(cents)`
     - `whole = abs_cents // 100`
     - `frac = abs_cents % 100`
     - `sign = "-" if cents < 0 else ""`
     - `return f"{sign}{whole}.{frac:02}"`
   - Let's test: `cents = -5` -> `abs_cents = 5` -> `whole = 0`, `frac = 5` -> `"-0.05"`. Correct.
   - `cents = -1234` -> `abs_cents = 1234` -> `whole = 12`, `frac = 34` -> `"-12.34"`. Correct.
   - `cents = 0` -> `abs_cents = 0` -> `whole = 0`, `frac = 0` -> `"0.00"`. Correct.
   - So replace the return line with:
     ```python
     sign = "-" if cents < 0 else ""
     return "%s%d.%02d" % (sign, abs(cents) // 100, abs(cents) % 100)
     ```
   - Or using f-strings (though the original uses `%` formatting, I'll stick to `%` to keep style consistent, or just use f-strings if allowed, but the prompt says "keeping every name and signature", doesn't restrict formatting style. I'll stick to `%` for consistency).
   - Actually, `abs(cents) // 100` and `abs(cents) % 100` is fine.

4.  **Check `parse_cents` for consistency:**
   - `parse_cents` handles negative numbers correctly: `sign = -1`, `text = "0.05"`, `whole="0"`, `fraction="05"`, returns `-1 * (0*100 + 5) = -5`. Correct.
   - The docstring for `format_cents` says `-5 -> "-0.05"`, which matches our fix.

5.  **Review `split_cents` logic again:**
   - Let's trace `split_cents(100, [1, 1, 1])` with the fix:
     - `lost = [1, 1, 1]`
     - `order = sorted([0, 1, 2], key=lambda i: (-1, i))` -> `[( -1, 0), (-1, 1), (-1, 2)]` -> indices `[0, 1, 2]`
     - `missing = 1`
     - `order[:1]` is `[0]`
     - `shares[0] += 1` -> `[34, 33, 33]`. Correct.
   - What about `split_cents(10, [3, 3, 4])`?
     - `weight_sum = 10`
     - `shares = [3, 3, 4]`
     - `lost = [1, 1, 2]`
     - `missing = 0`
     - `order` doesn't matter. Returns `[3, 3, 4]`. Correct.
   - What about `split_cents(10, [1, 2, 3])`?
     - `weight_sum = 6`
     - `shares = [1, 3, 5]` (10//6=1, 20//6=3, 30//6=5) -> sum=9
     - `lost = [4, 2, 0]`
     - `missing = 1`
     - `order = sorted([0, 1, 2], key=lambda i: (-lost[i], i))`
       - i=0: (-4, 0)
       - i=1: (-2, 1)
       - i=2: (0, 2)
       - Sorted: `[( -4, 0), (-2, 1), (0, 2)]` -> indices `[0, 1, 2]`
     - `order[:1]` is `[0]`. `shares[0] += 1` -> `[2, 3, 5]`. Sum=10. Correct.
   - The fix is solid.

6.  **Construct the final code:**
   - I will replace the `split_cents` sorting line and the `format_cents` return line.
   - Keep all other code exactly as is.
   - Check imports: none.
   - Check signatures: unchanged.
   - Check docstrings: unchanged.
   - One minor thing: `format_cents` uses `"%d.%02d" % (cents // 100, cents % 100)`. I'll change it to handle negatives properly.
   - Let's write it out carefully.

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
       sign = "-" if cents < 0 else ""
       return "%s%d.%02d" % (sign, abs(cents) // 100, abs(cents) % 100)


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

   Wait, let's double check `format_cents` with `cents = 0`. `abs(0)//100 = 0`, `abs(0)%100 = 0`, `sign = ""`. Returns `"0.00"`. Correct.
   `cents = -5`. `abs(-5)//100 = 0`, `abs(-5)%100 = 5`, `sign = "-"`. Returns `"-0.05"`. Correct.
   `cents = -1234`. `abs(-1234)//100 = 12`, `abs(-1234)%100 = 34`, `sign = "-"`. Returns `"-12.34"`. Correct.

   Check `split_cents` sorting again. Original: `key=lambda i: (lost[i], i), reverse=True`.
   My fix: `key=lambda i: (-lost[i], i)`.
   Does it preserve the exact behavior for distinct `lost` values? Yes.
   Does it fix the tie-breaking? Yes, smaller `i` comes first because `i` is sorted ascending.
   Is there any edge case? `weights` could be empty? The check `weight_sum <= 0` handles it (sum of empty is 0, raises ValueError). `range(len(weights))` would be empty, `order` empty, loop doesn't run, returns `[]`. Correct.
   What if `missing` is 0? `order[:0]` is `[]`, loop doesn't run. Correct.
   All good.

   One minor point: `format_cents` docstring says `-5 -> "-0.05"`. My fix matches.
   The prompt says "keeping every name and signature". I haven't changed any names or signatures.
   I'll output the complete corrected module.

   Let's verify the exact code block format requested.
   "Reply with the complete corrected module in one Python code block, keeping every name and signature."

   I will paste the full module with the two fixes applied.
   Check `split_cents` line: `order = sorted(range(len(weights)), key=lambda i: (-lost[i], i))`
   Check `format_cents` line:
   ```python
       sign = "-" if cents < 0 else ""
       return "%s%d.%02d" % (sign, abs(cents) // 100, abs(cents) % 100)
   ```
   All looks solid.

   One thing: `parse_cents` uses `text.partition(".")`. If `text` is `"12.34"`, `whole="12"`, `dot="."`, `fraction="34"`. Correct.
   If `text` is `"-0.05"`, `sign=-1`, `text="0.05"`, `whole="0"`, `dot="."`, `fraction="05"`. `int("0")*100 + int("05") = 5`. Returns `-5`. Correct.

   Everything is consistent.

   Final check of the code:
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
       sign = "-" if cents < 0 else ""
       return "%s%d.%02d" % (sign, abs(cents) // 100, abs(cents) % 100)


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

   The fixes are:
   1. `split_cents`: Changed sorting key to `(-lost[i], i)` and removed `reverse=True` so that smaller indices get priority when fractions are equal.
   2. `format_cents`: Handled negative numbers by taking the absolute value for division/modulo and prepending a sign.

   All constraints met. Output matches request.
   I will produce the response now. 
   One minor consideration: `abs(cents) // 100` and `abs(cents) % 100` works perfectly. Alternatively, `divmod(abs(cents), 100)` could be used, but the current style is fine.
   I'll stick to the exact code block.
   Ready. 
   Output matches the final code block.✅
   Self-Correction/Verification during thought:
   Wait, let's verify `split_cents` tie-breaking logic again.
   Original: `key=lambda i: (lost[i], i), reverse=True`
   This sorts by `lost` descending, then `i` descending. So index 2 gets priority over 1 over 0.
   We want index 0 to get priority over 1 over 2.
   My fix: `key=lambda i: (-lost[i], i)` (default ascending sort)
   This sorts by `-lost` ascending (i.e., `lost` descending), then `i` ascending. So index 0 gets priority. Correct.
   Another option: `key=lambda i: (lost[i], -i), reverse=True` -> sorts by `lost` descending, then `-i` descending (i.e., `i` ascending). Also works.
   I'll stick with `key=lambda i: (-lost[i], i)` as it's cleaner.

   Check `format_cents` again:
   `cents = -5`
   `sign = "-"`
   `abs(cents) // 100 = 0`
   `abs(cents) % 100 = 5`
   `"%s%d.%02d" % ("-", 0, 5)` -> `"-0.05"`. Correct.
   `cents = -1234`
   `sign = "-"`
   `abs(cents) // 100 = 12`
   `abs(cents) % 100 = 34`
   `"-12.34"`. Correct.
   `cents = 0`
   `sign = ""`
   `0 // 100 = 0`, `0 % 100 = 0`
   `"0.00"`. Correct.
   `cents = 1234`
   `sign = ""`
   `12`, `34`
   `"12.34"`. Correct.

   All good.
   I will generate the response. 
   One detail: `parse_cents` docstring says `"-0.05" -> -5`. My `format_cents` now produces `"-0.05"` for `-5`, so they are inverses. Perfect.
   The code is ready.✅
   Output matches request. 
   Proceeds. 
   [Output Generation] -> *Self-Correction/Refinement during generation prep*: 
   I should make sure the indentation and formatting exactly match the original style. The original uses 4 spaces. I'll keep it.
   The prompt says "keeping every name and signature". I haven't changed them.
   All good. 
   Output matches the final code block. 
   [Done] 
   *Self-Correction/Verification during thought*: 
   Wait, is there any chance `split_cents`'s `lost` calculation could be negative? No, `total >= 0`, `weight_sum > 0`, `w >= 0`, so `total * w % weight_sum` is always `>= 0`.
   What about `missing`? `total - sum(shares)` is always `>= 0` because `shares` are floor divisions.
   Everything is safe.
   Final code is ready.✅
   Output generation. 
   [Output] -> *Proceeds*
</think>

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
    sign = "-" if cents < 0 else ""
    return "%s%d.%02d" % (sign, abs(cents) // 100, abs(cents) % 100)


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