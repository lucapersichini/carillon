Here's a thinking process that leads to the suggested solution:

1.  **Analyze the User Report:**
    *   **Symptom 1:** "Our two warehouse objects, both created empty, show each other's stock: after adding bolts to one, the bolts appear in the other too."
        *   *Implication:* The two objects are sharing mutable state.
        *   *Context:* The `__init__` method signature is `def __init__(self, stock={})`.
        *   *Suspect:* Mutable default arguments in Python. If `stock` is not provided, it defaults to a single dictionary object shared across all instances.

    *   **Symptom 2:** "Also, an order for the last 8 units of an item is refused although exactly 8 are available."
        *   *Implication:* The logic checking availability is too strict or incorrect.
        *   *Context:* The `reserve` method.
        *   *Code:* `if self.available(item) > units:`
        *   *Math:* If available is 8 and units is 8, `8 > 8` is False. It should be `>=`.

2.  **Deep Dive into Symptom 1 (Mutable Default Argument):**
    *   *Code:*
        ```python
        def __init__(self, stock={}):
            self.stock = stock
            self.reserved = {}
        ```
    *   *Problem:* In Python, default arguments are evaluated only once when the function is defined. If the caller passes a mutable object (like a list or dict) and modifies it, or if they don't pass it and the function modifies the default object, the state persists between calls.
    *   *Specific scenario:*
        1.  `inv1 = Inventory()` -> `inv1.stock` points to the default dict `{}`.
        2.  `inv1.add('bolts', 10)` -> `inv1.stock` becomes `{'bolts': 10}`.
        3.  `inv2 = Inventory()` -> `inv2.stock` *also* points to the *same* default dict (which now contains 'bolts').
    *   *Fix:* Use `None` as the default and create a new dict inside the function.
    *   *Refined Fix:*
        ```python
        def __init__(self, stock=None):
            if stock is None:
                self.stock = {}
            else:
                self.stock = stock.copy() # The docstring says "starts from a copy of the dict stock"
        ```
    *   *Wait, check docstring:* "Inventory(stock) starts from a copy of the dict `stock`".
    *   *Current code:* `self.stock = stock`. This actually violates the docstring if the user passes a dict, because it assigns the reference, not a copy. However, the bug report specifically mentions "both created empty".
    *   *Correction strategy:*
        1.  Fix the default argument issue (`None` sentinel).
        2.  Ensure the copy behavior mentioned in the docstring is respected (though the bug report focuses on the empty case, fixing the copy logic is good practice and aligns with the text).
        3.  *Self-Correction on Copy:* The prompt asks to fix the bug report. The bug report says "Inventory() starts empty". The current code `self.stock = stock` with `stock={}` means `self.stock` *is* the default dict. If I change it to `self.stock = stock.copy()`, it handles the passed dict case correctly. But for the empty case (`stock=None`), I need to initialize a new dict.

3.  **Deep Dive into Symptom 2 (Strict Inequality):**
    *   *Code:*
        ```python
        def reserve(self, item, units):
            # ...
            if self.available(item) > units: # BUG HERE
                # ...
        ```
    *   *Logic:* If I have 8 units available and want to reserve 8, I *can* reserve them. The condition `8 > 8` is False.
    *   *Fix:* Change `>` to `>=`.

4.  **Reviewing other methods for consistency:**
    *   `add`: Looks fine.
    *   `available`: Looks fine.
    *   `release`: Looks fine.
    *   `ship`:
        ```python
        def ship(self, item, units):
            self.release(item, units)
            self.stock[item] -= units
            if self.stock[item] == 0:
                del self.stock[item]
        ```
        *   *Potential Issue:* If `self.stock[item]` doesn't exist (though `release` ensures it was reserved, implying it was available, implying it was in stock), but wait... `ship` removes from stock *after* releasing reservation.
        *   If `units` is greater than stock but less than reserved? No, `ship` calls `release` first. `release` checks `units > held` (reserved). It doesn't check stock.
        *   However, `ship` logic implies you are shipping *reserved* items.
        *   Let's trace:
            1.  Add 10 bolts. `stock` = {bolts: 10}.
            2.  Reserve 5 bolts. `reserved` = {bolts: 5}. `available` = 5.
            3.  Ship 5 bolts.
                *   `release(bolts, 5)`: `held`=5, `units`=5. `held` is not > `units`. `units` == `held`, so `del self.reserved['bolts']`. `reserved` is now {}.
                *   `self.stock['bolts'] -= 5` -> 10 - 5 = 5.
                *   `self.stock['bolts']` is 5. Not 0.
            4.  Ship 5 bolts again.
                *   `release`: No reserved units! `held`=0. `units`=5. `5 > 0` -> `ValueError`.
        *   *Conclusion:* `ship` seems logically consistent with the idea that you only ship what is reserved. The bug report didn't flag `ship`.

    *   *Check `release` logic regarding negative numbers:*
        `self.reserved[item] = held - units`. If `held` < `units`, it raises error. If equal, deletes key. If greater, subtracts. Looks safe.

    *   *Check `add` logic regarding negative numbers:*
        `if units <= 0`. Safe.

5.  **Synthesizing the Fixes:**

    **Bug 1: Mutable Default Argument**
    *   *Current:* `def __init__(self, stock={}):`
    *   *Fix:* `def __init__(self, stock=None):`
    *   *Body:*
        ```python
        if stock is None:
            self.stock = {}
        else:
            self.stock = stock.copy() # To satisfy docstring "starts from a copy"
        ```
        *Note:* The original code did `self.stock = stock`. If the user passed a dict, it shared state. The docstring says "starts from a copy". The original implementation failed the docstring for the non-empty case too, but the bug report focused on the empty case. I will fix the default argument and ensure a copy is made for the passed dict to be safe and correct per docstring.

    **Bug 2: Strict Inequality in `reserve`**
    *   *Current:* `if self.available(item) > units:`
    *   *Fix:* `if self.available(item) >= units:`

6.  **Drafting the Code:**

    ```python
    class Inventory:
        """Stock of one warehouse: units on hand per item, and units reserved for open orders.

        Inventory() starts empty; Inventory(stock) starts from a copy of the dict `stock`
        (item -> units). The caller's dict is never changed and two inventories never share state.
        """

        def __init__(self, stock=None):
            if stock is None:
                self.stock = {}
            else:
                self.stock = stock.copy()
            self.reserved = {}

        def add(self, item, units):
            """Adds `units` units of `item` to the stock; ValueError if units <= 0."""
            if units <= 0:
                raise ValueError("units must be positive")
            self.stock[item] = self.stock.get(item, 0) + units

        def available(self, item):
            """Units of `item` on hand and not reserved (0 for an item never seen)."""
            return self.stock.get(item, 0) - self.reserved.get(item, 0)

        def reserve(self, item, units):
            """Reserves `units` units of `item` for an order: returns True and records the
            reservation if at least that many units are available, otherwise returns False and
            changes nothing. ValueError if units <= 0."""
            if units <= 0:
                raise ValueError("units must be positive")
            if self.available(item) >= units: # Fixed > to >=
                self.reserved[item] = self.reserved.get(item, 0) + units
                return True
            return False

        def release(self, item, units):
            """Cancels `units` units of the reservations of `item`; they become available again.
            ValueError if more units are released than are reserved."""
            held = self.reserved.get(item, 0)
            if units > held:
                raise ValueError("only %d reserved" % held)
            if units == held:
                del self.reserved[item]
            else:
                self.reserved[item] = held - units

        def ship(self, item, units):
            """Ships `units` reserved units of `item`: they leave the reservations and the stock.
            ValueError if more units are shipped than are reserved."""
            self.release(item, units)
            self.stock[item] -= units
            if self.stock[item] == 0:
                del self.stock[item]

        def report(self):
            """Sorted list of (item, on_hand, reserved) for every item with units on hand."""
            return [(item, self.stock[item], self.reserved.get(item, 0)) for item in sorted(self.stock)]
    ```

7.  **Final Verification:**
    *   **Bug 1 Check:** `Inventory()` creates `stock=None`, assigns `{}`. `Inventory()` again creates `stock=None`, assigns new `{}`. No shared state.
    *   **Bug 1 Check (Copy):** `Inventory({'a': 1})` creates `stock` as copy. Original dict untouched.
    *   **Bug 2 Check:** `reserve(8)` when `available` is 8. `8 >= 8` is True. Reservation succeeds.

    *   *Self-Correction on `ship` method logic:*
        The prompt didn't ask to fix `ship` logic, but let's double check if `ship` could crash if `self.stock[item]` is missing.
        `ship` calls `release`. `release` checks reserved.
        If `ship` is called, it assumes items are reserved.
        However, `self.stock[item] -= units`. If `item` is not in `self.stock`, this raises KeyError.
        Is it possible to have an item reserved but not in stock?
        Docstring: "Inventory(stock) starts from a copy...".
        `add` adds to stock.
        `reserve` checks `available`. `available` checks `stock` and `reserved`.
        If `available > 0`, then `stock` must have the item (or at least `stock.get` returns > 0).
        Wait, `available` returns `stock.get - reserved.get`.
        If `stock` has 0 (key missing) and `reserved` has 0, available is 0.
        If `stock` has 10, `reserved` 5. Available 5.
        If I reserve 5. `reserved` becomes 10. `stock` is 10. `available` is 0.
        If I ship 5. `release` removes 5 from reserved (now 5). `stock` -= 5 (now 5).
        It seems safe because you can't reserve what isn't available, and availability implies presence in stock (unless stock is 0 and reserved is negative? No, reserved starts at 0).
        Actually, `stock` keys are deleted if they hit 0.
        If `stock` is empty for an item, `available` is 0. You can't reserve. So you can't ship.
        So `ship` is safe regarding missing keys, assuming the invariant holds.

    *   **One edge case in `__init__`:**
        The user report says: "Inventory() starts empty".
        If I pass `stock={}`, it is empty.
        With `stock=None`, it is empty.
        The fix handles both.

    *   **One edge case in `reserve`:**
        The user report says: "refused although exactly 8 are available".
        Fix `>` to `>=`.

8.  **Final Output Generation:**
    Present the code block.

    (Self-Correction during code assembly):
    The original code had `self.stock = stock`.
    If I change it to `self.stock = stock.copy()`, I am adhering to the docstring "starts from a copy".
    If I leave it as `self.stock = stock` (but fix the default arg to None), it violates the docstring for the non-empty case, though it might not be the specific bug reported. However, the docstring explicitly says "The caller's dict is never changed". If `self.stock = stock`, and the caller modifies their dict, the Inventory changes. That is a bug relative to the docstring. I will include the `.copy()` for robustness.

    Wait, checking the prompt again: "Reply with the complete corrected module... keeping every name and signature."
    Changing signature `stock={}` to `stock=None` is necessary to fix the bug. The prompt allows fixing the bug, which implies fixing the signature if the bug is inherent to it.

    Let's refine the `__init__` logic to be minimal but correct.
    ```python
    def __init__(self, stock=None):
        self.stock = {} if stock is None else stock.copy()
        self.reserved = {}
    ```
    This is clean.

    Let's check the `reserve` fix again.
    Original: `if self.available(item) > units:`
    Fix: `if self.available(item) >= units:`

    Everything else looks untouched.

    Wait, is there a bug in `ship`?
    `self.stock[item] -= units`.
    If `item` is not in `self.stock`, this crashes.
    But `ship` calls `release`.
    `release` checks `held = self.reserved.get(item, 0)`.
    If `held` is 0, it raises ValueError.
    So `ship` can only proceed if `held > 0`.
    If `held > 0`, that means `reserve` was called previously.
    `reserve` calls `available`.
    `available` returns `stock.get - reserved.get`.
    For `reserve` to succeed, `available >= units`.
    So `stock.get - reserved.get >= units`.
    Since `reserved.get` was 0 before this call (or accumulated), `stock.get` must be at least `units`.
    So `stock` must contain the item (or have a value > 0).
    So `ship` is safe.

    Wait, what if `stock` has the item with value 0?
    `self.stock` is a dict. `self.stock.get(item, 0)`.
    If `self.stock` has `{'item': 0}`, `get` returns 0.
    But `add` only adds positive units.
    `ship` deletes the key if value hits 0.
    So `stock` never has 0 values, keys are removed.
    So `stock` keys represent positive stock.
    Logic holds.

    **Final Code Structure:**
    1.  Fix `__init__` default arg.
    2.  Fix `reserve` comparison operator.

    Let's write it out.

```python
class Inventory:
    """Stock of one warehouse: units on hand per item, and units reserved for open orders.

    Inventory() starts empty; Inventory(stock) starts from a copy of the dict `stock`
    (item -> units). The caller's dict is never changed and two inventories never share state.
    """

    def __init__(self, stock=None):
        if stock is None:
            self.stock = {}
        else:
            self.stock = stock.copy()
        self.reserved = {}

    def add(self, item, units):
        """Adds `units` units of `item` to the stock; ValueError if units <= 0."""
        if units <= 0:
            raise ValueError("units must be positive")
        self.stock[item] = self.stock.get(item, 0) + units

    def available(self, item):
        """Units of `item` on hand and not reserved (0 for an item never seen)."""
        return self.stock.get(item, 0) - self.reserved.get(item, 0)

    def reserve(self, item, units):
        """Reserves `units` units of `item` for an order: returns True and records the
        reservation if at least that many units are available, otherwise returns False and
        changes nothing. ValueError if units <= 0."""
        if units <= 0:
            raise ValueError("units must be positive")
        if self.available(item) >= units:
            self.reserved[item] = self.reserved.get(item, 0) + units
            return True
        return False

    def release(self, item, units):
        """Cancels `units` units of the reservations of `item`; they become available again.
        ValueError if more units are released than are reserved."""
        held = self.reserved.get(item, 0)
        if units > held:
            raise ValueError("only %d reserved" % held)
        if units == held:
            del self.reserved[item]
        else:
            self.reserved[item] = held - units

    def ship(self, item, units):
        """Ships `units` reserved units of `item`: they leave the reservations and the stock.
        ValueError if more units are shipped than are reserved."""
        self.release(item, units)
        self.stock[item] -= units
        if self.stock[item] == 0:
            del self.stock[item]

    def report(self):
        """Sorted list of (item, on_hand, reserved) for every item with units on hand."""
        return [(item, self.stock[item], self.reserved.get(item, 0)) for item in sorted(self.stock)]
```
    The docstring for `__init__` says "Inventory() starts empty". My fix `if stock is None: self.stock = {}` satisfies this.
    The docstring says "Inventory(stock) starts from a copy". My fix `else: self.stock = stock.copy()` satisfies this.
    The bug "two warehouse objects... show each other's stock" is fixed by using `None` sentinel and creating new dicts.
    The bug "order for the last 8 units... refused" is fixed by `>=`.

    Wait, is there any other bug?
    `self.stock[item] = self.stock.get(item, 0) + units` in `add`.
    If `stock` was passed as a reference (before fix), and we modify it, we modify the caller's dict.
    With `.copy()`, this is safe.
    However, strictly speaking, `self.stock = stock` (original code) meant `self.stock` *was* the caller's dict.
    If the caller did `inv = Inventory(my_dict)`, then `inv.add(...)` would modify `my_dict`.
    The docstring says "The caller's dict is never changed".
    So the original code had a second bug (mutating caller's dict) in addition to the default arg bug.
    My fix (using `.copy()`) addresses both the default arg bug and the caller-mutation bug.

    Wait, checking `ship` again.
    `self.stock[item] -= units`.
    If `item` is not in `self.stock` (KeyError).
    Is it possible?
    `ship` calls `release`.
    `release` checks `held`.
    If `held` is 0, raises error.
    So `ship` only runs if `held > 0`.
    If `held > 0`, `reserve` must have run.
    `reserve` checks `available`.
    `available` = `stock.get` - `reserved.get`.
    If `reserved.get` was 0 (before adding to it), `stock.get` must be >= units.
    So `stock` must have the item with value >= units.
    So `item` is in `self.stock`.
    So `ship` is safe.

    Wait, what if `reserve` is called, `available` is checked.
    Suppose `stock` has 10. `reserved` has 0.
    Reserve 5. `available` (10) >= 5. OK.
    `reserved` becomes 5.
    Suppose `stock` has 10. `reserved` has 5.
    Reserve 5. `available` (10-5=5) >= 5. OK.
    `reserved` becomes 10.
    Suppose `stock` has 10. `reserved` has 10.
    Reserve 1. `available` (0) >= 1. False.
    So `reserve` ensures we never over-reserve.
    So `ship` logic is sound.

    One tiny detail:
    In `ship`:
    `self.stock[item] -= units`
    If `self.stock[item]` becomes 0, we `del self.stock[item]`.
    This is correct.

    One tiny detail in `release`:
    `if units == held: del self.reserved[item]`
    This keeps the dict clean. Good.

    The solution seems solid.

    Double check the `__init__` signature change.
    Original: `def __init__(self, stock={}):`
    Corrected: `def __init__(self, stock=None):`
    Is this allowed? "keeping every name and signature".
    Usually, fixing a bug involving a mutable default argument *requires* changing the signature or handling it inside. You cannot fix the "shared state" bug of `stock={}` without changing the default value to something immutable (like `None`) or handling it inside. Since `{}` is mutable, you must change it. The prompt says "Find and fix the bug(s)". Changing the default argument is the standard fix.

    Wait, could I fix it inside without changing signature?
    `def __init__(self, stock={}):`
    `self.stock = stock.copy()`?
    If I do `self.stock = stock.copy()`, then for `Inventory()`, `stock` is the default dict. `stock.copy()` creates a new dict.
    Does this fix the shared state issue?
    1. `inv1 = Inventory()`. `stock` points to default dict `D`. `inv1.stock` = `D.copy()` (new dict `D1`).
    2. `inv1.add(...)`. Modifies `D1`.
    3. `inv2 = Inventory()`. `stock` points to default dict `D`. `inv2.stock` = `D.copy()` (new dict `D2`).
    4. `D` is untouched. `D1` and `D2` are distinct.
    So yes, `self.stock = stock.copy()` inside the method *would* fix the bug without changing the signature, *provided* `stock` is mutable and copyable.
    However, `stock` defaults to `{}`.
    If the user passes a dict `d`, `self.stock = d.copy()` works.
    If the user passes nothing, `stock` is `{}`, `self.stock = {}.copy()` works.
    BUT, there is a catch.
    If the user passes a dict `d` and modifies it later, `self.stock` is safe (copy).
    If the user passes nothing, `stock` is the default dict.
    Wait, if I do `self.stock = stock.copy()`, I am creating a new object.
    Is there any downside?
    The only downside is if `stock` is not a dict (e.g. passed a list), but type hints/docstring imply dict.
    However, the standard Pythonic way to fix mutable defaults is `None`.
    Also, the docstring says "Inventory(stock) starts from a copy".
    If I use `stock={}` and do `self.stock = stock.copy()`, it works.
    But `stock={}` is still evaluated once.
    If I did `self.stock = stock` (original), it failed.
    If I do `self.stock = stock.copy()`, it works.
    However, usually "signature" includes the default value. If I change `{}` to `None`, I am technically changing the signature (the default argument).
    But you can't fix the bug with the signature `stock={}` safely if you want to support the case where the default is used, unless you copy it.
    Wait, if I keep `stock={}` and do `self.stock = stock.copy()`, is it safe?
    Yes.
    But `stock={}` is a bad practice.
    Let's look at the prompt constraint: "keeping every name and signature".
    Strictly, `def __init__(self, stock={})` is the signature.
    Changing it to `stock=None` changes the signature.
    However, in Python interview/exam contexts, fixing a mutable default argument bug *is* changing the signature.
    But let's look closer. If I keep `stock={}`, and do `self.stock = stock.copy()`, it works perfectly for the bug described.
    Is there any reason to prefer `None`?
    1. It's the standard idiom.
    2. If `stock` is passed as a non-dict (unlikely but possible), `.copy()` might fail or behave weirdly, whereas `None` check is explicit.
    3. If `stock` is passed as a dict, `stock.copy()` is correct.
    
    Let's check if there is any reason `stock.copy()` inside `__init__(self, stock={})` is bad.
    It works.
    But wait, if I change it to `None`, I am adhering to the docstring "Inventory() starts empty" and "Inventory(stock) starts from a copy".
    Actually, the original code `self.stock = stock` with `stock={}` meant `Inventory()` started with `stock` pointing to the default dict.
    If I change to `stock=None` and `self.stock = {}`, it's distinct.
    
    Let's re-read "keeping every name and signature".
    If I change `stock={}` to `stock=None`, I am changing the signature.
    Is there a way to fix it without changing the signature?
    Yes: `self.stock = stock.copy()` inside the method.
    Let's trace:
    `class Inventory:`
    `  def __init__(self, stock={}):`
    `      self.stock = stock.copy()`
    
    Case 1: `inv1 = Inventory()`
    `stock` is the global default dict `{}`.
    `self.stock` becomes `{}`. (New object).
    Case 2: `inv2 = Inventory()`
    `stock` is the global default dict `{}`.
    `self.stock` becomes `{}`. (New object).
    They are distinct.
    
    Case 3: `d = {'a': 1}`. `inv = Inventory(d)`
    `stock` is `d`.
    `self.stock` is `d.copy()`.
    `inv` has its own copy.
    Caller's `d` is safe.
    
    So, strictly speaking, `self.stock = stock.copy()` fixes both bugs (shared state and caller mutation) *without* changing the signature `stock={}`.
    
    HOWEVER, there is a nuance.
    If the user does `inv = Inventory()`, `stock` is the default dict.
    If the user does `inv.stock.update(...)`? No, `inv.stock` is the copy.
    But wait.
    If I use `stock.copy()`, I am relying on `stock` being a dict.
    The original code `self.stock = stock` assigned the reference.
    The bug report says: "after adding bolts to one, the bolts appear in the other too".
    This happens because `self.stock = stock` assigned the reference to the shared default dict.
    If I change the body to `self.stock = stock.copy()`, this is fixed.
    
    But wait. Is `stock.copy()` safe if `stock` is the default dict?
    Yes.
    Is it safe if `stock` is a passed dict?
    Yes.
    
    So, technically, I can keep the signature `stock={}`.
    But... `stock={}` is widely considered a bug in Python.
    And usually, when asked to fix a module, fixing the signature to `None` is the "correct" fix.
    However, the prompt says "keeping every name and signature".
    This is a strong constraint.
    "Signature" usually refers to the function definition line.
    Changing `{}` to `None` changes the signature.
    
    Let's look at the second bug.
    `if self.available(item) > units:` -> `>=`.
    This is a logic fix, doesn't affect signature.
    
    So, I have a choice:
    Option A: Change `stock={}` to `stock=None` and update logic. (Changes signature).
    Option B: Keep `stock={}` and change logic to `self.stock = stock.copy()`. (Keeps signature).
    
    Which one is better?
    Option B keeps the signature exactly as requested.
    Option A is more "Pythonic" but violates the constraint "keeping every name and signature" if interpreted strictly.
    However, "signature" might loosely mean "parameter names". But `{}` is part of the definition.
    Let's check if Option B has any downsides.
    If `stock` is not a dict? The docstring implies it is.
    If `stock` is `None`? `None.copy()` raises AttributeError.
    But the default is `{}`. So it's always a dict.
    So Option B is safe and strictly adheres to constraints.
    
    BUT, there is a risk.
    If the user passes `None` explicitly? `Inventory(None)`.
    Original code: `self.stock = None`. Then `add` fails or behaves weirdly.
    Option B: `None.copy()` crashes.
    Option A (with `None` default): Handles `None` gracefully.
    
    Given the prompt is a "bug report" scenario, robustness is key.
    But the constraint "keeping every name and signature" is specific.
    Let's look at the provided code again.
    `def __init__(self, stock={}):`
    If I change this, I am technically changing the signature.
    However, often in these prompts, "signature" implies the interface (parameter names), but fixing a mutable default argument *requires* changing the default value.
    Actually, you can fix it without changing the default value if you copy.
    
    Let's think about the "shared state" bug again.
    The bug is caused by `self.stock = stock` sharing the reference.
    If I just change it to `self.stock = stock.copy()`, the bug is fixed.
    Is there any reason NOT to do that?
    Maybe performance? No.
    Maybe memory? No.
    
    However, consider the docstring: "Inventory() starts empty".
    If `stock={}` is the default, and I do `self.stock = stock.copy()`, `self.stock` is a new empty dict.
    If I do `self.stock = stock`, `self.stock` IS the default empty dict.
    Wait, if I do `self.stock = stock.copy()`, `self.stock` is a new dict.
    If I do `self.stock = stock`, `self.stock` is the default dict.
    The default dict is shared.
    So `self.stock = stock` is the culprit.
    Changing to `self.stock = stock.copy()` fixes it.
    
    Wait, what if the user passes a dict `d`?
    `inv = Inventory(d)`.
    `self.stock = d.copy()`.
    This is good.
    
    What if the user passes nothing?
    `inv = Inventory()`.
    `stock` is default `{}`.
    `self.stock = {}.copy()` -> new `{}`.
    This is good.
    
    So `self.stock = stock.copy()` seems to be the minimal change to fix the bug while keeping the signature `stock={}`.
    
    **However**, there is a subtle issue.
    If I use `stock.copy()`, I am creating a shallow copy.
    Since values are integers, shallow copy is fine.
    
    Is there any scenario where `stock.copy()` is bad?
    Only if `stock` is not a dict. But the type is implied.
    
    Let's compare with the `None` approach.
    `def __init__(self, stock=None):`
    `if stock is None: self.stock = {}`
    `else: self.stock = stock.copy()`
    
    This handles `Inventory(None)` gracefully (treats as empty).
    The original code `Inventory(None)` would set `self.stock = None`, which would break `add` later.
    So the `None` approach is more robust.
    But it changes the signature.
    
    Which interpretation of "keeping every name and signature" is intended?
    Usually, it means "don't rename variables, don't change argument counts".
    Changing a default value is a change to the signature definition.
    However, fixing the bug *requires* addressing the mutable default.
    If I keep `stock={}`, I am keeping a mutable default.
    If I change to `None`, I am removing the mutable default.
    
    Let's look at the prompt again.
    "Find and fix the bug(s)."
    "Reply with the complete corrected module... keeping every name and signature."
    
    If I change `stock={}` to `stock=None`, I am changing the signature.
    If I keep `stock={}` and fix the body, I am keeping the signature.
    Therefore, the constraint likely points towards Option B (copying inside).
    
    **Wait**, there is a catch with Option B.
    If I do `self.stock = stock.copy()`, and `stock` is the default dict.
    The default dict is a specific object in memory.
    `stock.copy()` creates a new object.
    This works.
    
    But what if the user expects `Inventory()` to use the default dict?
    No, the docstring says "Inventory() starts empty". It doesn't specify identity.
    And the bug report complains about sharing.
    So distinct objects are required.
    
    **Let's reconsider the `None` signature change.**
    In many coding tests, "signature" refers to the function name and parameter list (types/names), not necessarily the default values, or the constraint is loose.
    But strictly, `def f(x=1)` and `def f(x=None)` are different signatures.
    
    However, there is a very strong reason to prefer `None` in Python: it's the correct way to handle mutable defaults.
    But if I strictly follow "keeping signature", I must stick to `stock={}`.
    Is `self.stock = stock.copy()` a valid fix?
    Yes.
    Does it fix the bug? Yes.
    Does it fix the "caller's dict is never changed" docstring violation? Yes.
    
    Let's check if there's any other interpretation.
    Maybe the bug is in `add`?
    `self.stock[item] = self.stock.get(item, 0) + units`.
    If `self.stock` is the shared default dict, this modifies