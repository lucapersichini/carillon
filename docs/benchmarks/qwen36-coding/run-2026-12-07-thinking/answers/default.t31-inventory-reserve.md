The user wants me to identify and fix bugs in the provided Python `Inventory` module.

**Bug Analysis:**

1.  **Bug 1: Mutable Default Argument**
    *   The `__init__` method signature is `def __init__(self, stock={})`.
    *   In Python, default arguments are evaluated only once when the function is defined.
    *   If `stock` is not provided, it defaults to the *same* dictionary object for every instance.
    *   The docstring says: "Inventory() starts empty; Inventory(stock) starts from a copy of the dict `stock`".
    *   However, the implementation `self.stock = stock` assigns the reference directly. Even if the default argument wasn't shared, assigning `self.stock = stock` means the caller's dict is modified if the caller modifies it later, or if the default dict is modified.
    *   The docstring explicitly states: "The caller's dict is never changed and two inventories never share state."
    *   To fix this, we need to handle the default argument correctly (usually `None`) and make a copy of the provided stock if it exists.
    *   Current code: `self.stock = stock`. If `stock` is the default `{}`, all instances share it. If `stock` is passed, it's a reference.
    *   Fix: `if stock is None: stock = {}` (or similar logic) and `self.stock = dict(stock)` or `stock.copy()`.

2.  **Bug 2: Logic Error in `reserve` method**
    *   The docstring says: "returns True and records the reservation if at least that many units are available".
    *   The code checks: `if self.available(item) > units:`.
    *   The comparison is strictly greater than (`>`).
    *   If `available(item)` is exactly equal to `units`, the condition fails, and it returns `False`.
    *   The user report says: "an order for the last 8 units of an item is refused although exactly 8 are available." This matches the logic error.
    *   Fix: Change `>` to `>=`.

**Detailed Walkthrough of Fixes:**

**Fixing `__init__`:**
Current:
```python
    def __init__(self, stock={}):
        self.stock = stock
        self.reserved = {}
```
Problem: `stock={}` is a mutable default. `self.stock = stock` shares the reference.
Docstring requirement: "Inventory(stock) starts from a copy of the dict `stock`".
Proposed Fix:
```python
    def __init__(self, stock=None):
        if stock is None:
            self.stock = {}
        else:
            self.stock = dict(stock) # or stock.copy()
        self.reserved = {}
```
Wait, looking at the docstring again: "Inventory() starts empty; Inventory(stock) starts from a copy of the dict `stock`".
If I change the signature to `stock=None`, it changes the signature slightly (though `None` is a common idiom). The prompt asks to "keep every name and signature".
Strictly speaking, `def __init__(self, stock={})` is the signature. Changing it to `stock=None` changes the signature text, but it's the standard fix for this bug. However, usually, "keep signature" implies keeping the parameter names and types, but fixing the implementation is the goal. If I keep `stock={}`, the bug persists.
Let's look at the constraint: "Reply with the complete corrected module... keeping every name and signature."
If I change `stock={}` to `stock=None`, I am technically changing the signature string. But keeping `stock={}` makes the bug impossible to fix without changing the signature or using a workaround inside.
Actually, the standard fix for mutable default arguments is to change the default to `None`. Is there a way to keep `stock={}`?
If I keep `stock={}`, `self.stock = stock` still shares the state.
Maybe I can do `self.stock = stock.copy()`?
If `stock` is the default `{}`, `stock.copy()` creates a new empty dict.
If `stock` is passed, `stock.copy()` creates a new dict.
So, `self.stock = stock.copy()` fixes the sharing issue *if* `stock` is not None.
But wait, if `stock` is the default `{}`, `stock` is the shared object. `stock.copy()` creates a new object. So `self.stock` points to the new object.
However, if the user passes a dict, `self.stock = stock.copy()` creates a copy.
But what if the user passes `None`? The current signature doesn't allow `None` as a default, but a user could pass `None`. The code `self.stock = stock` would set `self.stock` to `None`. Then `self.stock.get` would fail.
The docstring says `Inventory(stock)` starts from a copy. It implies `stock` is a dict.
If I change the default to `None`, I change the signature.
Let's re-read the prompt constraint carefully: "keeping every name and signature".
This is a bit ambiguous. Does it mean the text of the function definition line must remain identical? Or just the interface?
If I must keep `def __init__(self, stock={})`, I can fix the body.
Inside `__init__`:
```python
    def __init__(self, stock={}):
        # stock is the default dict object if not provided, or the passed dict.
        # We need to copy it to avoid sharing state.
        self.stock = stock.copy() 
        self.reserved = {}
```
Does this work?
Case 1: `Inventory()` called. `stock` is the module-level default dict `{}`. `stock.copy()` creates a new empty dict. `self.stock` is new. `self.reserved` is new. No sharing.
Case 2: `Inventory({'a': 1})` called. `stock` is the passed dict. `stock.copy()` creates a new dict. `self.stock` is new. Caller's dict is untouched.
Case 3: `Inventory({'a': 1})` called, then caller modifies passed dict. `self.stock` is unaffected.
Case 4: `Inventory()` called twice. First call creates copy of default. Second call creates copy of default. They are distinct.
This seems to satisfy the requirements and keeps the signature exactly as is.

Wait, is `stock.copy()` available in all Python versions? Yes, dicts have `.copy()` since forever.
Is there any edge case?
What if `stock` is not a dict? The docstring implies it's a dict.
What if `stock` is `None`? The signature `stock={}` prevents passing `None` as default, but a user could pass `None`. `None.copy()` raises AttributeError. But the docstring says `Inventory(stock)` starts from a copy of the dict `stock`. It doesn't mention `None`.
However, the standard Pythonic way is `stock=None`. But if I am constrained to keep the signature, `stock.copy()` is the way.

Let's check the second bug.

**Fixing `reserve`:**
Current:
```python
    def reserve(self, item, units):
        # ...
        if self.available(item) > units:
            self.reserved[item] = self.reserved.get(item, 0) + units
            return True
        return False
```
User report: "order for the last 8 units ... refused although exactly 8 are available".
`available` returns 8. `units` is 8. `8 > 8` is False. Returns False.
Fix: `if self.available(item) >= units:`.

**Let's double check the `ship` method.**
```python
    def ship(self, item, units):
        """Ships `units` reserved units of `item`: they leave the reservations and the stock.
        ValueError if more units are shipped than are reserved."""
        self.release(item, units)
        self.stock[item] -= units
        if self.stock[item] == 0:
            del self.stock[item]
```
`release` checks if `units > held` (reserved). If valid, it reduces reserved.
Then `self.stock[item] -= units`.
Wait. `ship` removes units from stock *and* removes them from reservation.
If I have 10 items, reserve 5. Stock=10, Reserved=5. Available=5.
Ship 5.
`release(5)` -> Reserved becomes 0.
`self.stock[item] -= 5` -> Stock becomes 5.
Result: Stock=5, Reserved=0.
Is this correct?
"Ships `units` reserved units of `item`: they leave the reservations and the stock."
Yes. If you ship reserved units, you are fulfilling an order. The units are gone from stock, and the reservation is cleared.
Wait, if I ship 5 reserved units, I am taking 5 units out of the warehouse.
If I had 10, reserved 5. I have 5 available.
If I ship 5, I am taking the available ones? Or the reserved ones?
The docstring says "Ships `units` reserved units". This implies the units being shipped are the ones that were reserved.
If I reserve 5, those 5 are earmarked.
If I ship 5, I am taking those 5.
So Stock should decrease by 5. Reserved should decrease by 5.
Logic holds.

However, look at `release`.
`release` reduces reserved.
If `release` is called, it assumes the units were reserved.
If `ship` calls `release`, it assumes the units to be shipped were reserved.
Is it possible to ship units that weren't reserved?
The docstring says "Ships `units` reserved units". So yes, it assumes they are reserved.
But wait, if I have 10 items. I reserve 5.
Stock=10, Reserved=5.
If I ship 5.
`release(5)` -> Reserved=0.
Stock -= 5 -> Stock=5.
This seems correct.

What if I ship 10?
`release(10)` -> ValueError (only 5 reserved).
Correct.

What if I ship 0?
`release(0)` -> held=5, units=0. 0 > 5 False. 0 == 5 False. Reserved stays 5.
Stock -= 0 -> Stock stays 10.
Correct.

Wait, check `release` logic again.
```python
    def release(self, item, units):
        held = self.reserved.get(item, 0)
        if units > held:
            raise ValueError("only %d reserved" % held)
        if units == held:
            del self.reserved[item]
        else:
            self.reserved[item] = held - units
```
If `units` is 0. `held` is 5. `0 > 5` False. `0 == 5` False. `self.reserved[item] = 5 - 0 = 5`. No change.
Seems okay.

**Let's check `add` method.**
```python
    def add(self, item, units):
        if units <= 0:
            raise ValueError("units must be positive")
        self.stock[item] = self.stock.get(item, 0) + units
```
If `item` not in stock, `get` returns 0. Sets to `units`.
If `item` in stock, adds `units`.
Seems correct.

**Let's check `available` method.**
```python
    def available(self, item):
        return self.stock.get(item, 0) - self.reserved.get(item, 0)
```
If item not in stock, 0. If not reserved, 0. Result 0.
If item in stock (10), reserved (5). 10 - 5 = 5.
Seems correct.

**Let's check `report` method.**
```python
    def report(self):
        return [(item, self.stock[item], self.reserved.get(item, 0)) for item in sorted(self.stock)]
```
Iterates over keys in `self.stock`.
Returns tuple (item, stock_count, reserved_count).
Seems correct.

**Summary of Bugs:**
1.  **Mutable Default Argument / Shared State**: `def __init__(self, stock={})` creates a shared dictionary. Also `self.stock = stock` assigns reference.
    *   Fix: `self.stock = stock.copy()` inside `__init__`.
    *   Wait, if `stock` is the default `{}`, `stock.copy()` works.
    *   If `stock` is passed, `stock.copy()` works.
    *   Does this satisfy "Inventory() starts empty"? Yes, `{}.copy()` is `{}`.
    *   Does this satisfy "Inventory(stock) starts from a copy"? Yes.
    *   Does this satisfy "caller's dict is never changed"? Yes, because we copy.
    *   Does this satisfy "two inventories never share state"? Yes, because we copy.
    *   Does this keep signature? Yes.

    *Alternative Fix*: Change signature to `stock=None` and handle it. But prompt says "keeping every name and signature". I will stick to `stock.copy()`.
    *Self-Correction*: Is `stock.copy()` safe if `stock` is not a dict? The docstring says `stock` is a dict. If it's not, it crashes, but that's expected behavior for invalid input.
    *One detail*: If `stock` is the default `{}`, it is a dict.
    *Is there any risk?* If `stock` is `None` (passed explicitly), `None.copy()` crashes. But the signature `stock={}` makes it hard to pass `None` as default, but easy to pass `None` explicitly. However, the docstring restricts usage to dicts. I'll assume valid input based on docstring.

    *Actually*, there is a subtle issue with `stock={}`.
    If I run:
    ```python
    inv1 = Inventory()
    inv2 = Inventory()
    inv1.add('a', 1)
    print(inv2.stock) # Should be {}
    ```
    With `self.stock = stock` (original code):
    `inv1.stock` points to default dict. `inv2.stock` points to default dict.
    `inv1.add` modifies default dict. `inv2.stock` sees change. Bug confirmed.

    With `self.stock = stock.copy()`:
    `inv1` gets copy of default dict. `inv2` gets copy of default dict.
    `inv1.add` modifies `inv1`'s copy. `inv2`'s copy is untouched. Bug fixed.

    What about `Inventory({'a': 1})`?
    `inv1 = Inventory({'a': 1})`
    `self.stock = {'a': 1}.copy()` -> `{'a': 1}`.
    Caller's dict `{'a': 1}` is untouched.
    If caller does `d = {'a': 1}; inv = Inventory(d); d['b'] = 2`, `inv.stock` is `{'a': 1}`. Correct.

    So `stock.copy()` is the correct fix for the first bug while keeping signature.

2.  **Logic Error in `reserve`**: `>` vs `>=`.
    *   Fix: Change `>` to `>=`.

**Let's verify the code structure.**

```python
class Inventory:
    """Stock of one warehouse: units on hand per item, and units reserved for open orders.

    Inventory() starts empty; Inventory(stock) starts from a copy of the dict `stock`
    (item -> units). The caller's dict is never changed and two inventories never share state.
    """

    def __init__(self, stock={}):
        # Fix 1: Copy the stock to avoid sharing state with caller or other instances
        # If stock is the default {}, .copy() creates a new empty dict.
        # If stock is passed, .copy() creates a new dict.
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
        # Fix 2: Allow reserving exactly the available amount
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

**Wait, checking `ship` logic again.**
`self.stock[item] -= units`
If `self.stock[item]` is not present (key error)?
`ship` calls `release` first. `release` checks `held` (reserved).
If `units` > `held`, `release` raises ValueError.
So `ship` only proceeds if `units` <= `held`.
If `units` <= `held`, then `units` must be <= `available` (since `available` = `stock` - `reserved`, and `held` is `reserved`).
Wait. `available` = `stock` - `reserved`.
If `units` <= `reserved`, does that imply `units` <= `stock`?
Not necessarily.
Example: Stock = 5, Reserved = 10. (This state is impossible if logic is correct, because you can't reserve more than available).
Let's check `reserve` logic.
`reserve` checks `available(item) >= units`.
`available` = `stock` - `reserved`.
So `stock` - `reserved` >= `units` => `stock` >= `reserved` + `units`.
So `stock` is always >= `reserved`.
Therefore, if `units` <= `reserved`, then `units` <= `stock`.
So `self.stock[item]` will exist and be >= `units`.
So `self.stock[item] -= units` is safe.
Wait, `self.stock[item]` might not exist if count is 0?
But if count is 0, `stock` is 0. `reserved` must be 0. `units` must be 0.
If `units` > 0, `reserved` > 0, so `stock` > 0.
So `self.stock[item]` exists.
Wait, `ship` deletes key if 0.
If `stock` becomes 0, it is deleted.
Next time `ship` is called?
If `stock` is deleted, `self.stock[item]` access raises KeyError.
But if `stock` is 0, `reserved` must be 0 (since `stock` >= `reserved`).
If `reserved` is 0, `release` raises ValueError for `units` > 0.
So `ship` cannot be called with `units` > 0 if stock is 0.
So `self.stock[item]` access is safe.

**One edge case in `ship`:**
`self.stock[item] -= units`
If `self.stock` is a dict, this works.
But wait, `self.stock` is initialized as `stock.copy()`.
If `stock` was passed as a dict, `self.stock` is a dict.
Is it possible `self.stock` is not a dict? No.

**Checking `release` logic for `del self.reserved[item]`**
If `units == held`, we delete the key.
If `units < held`, we update value.
Seems fine.

**Checking `reserve` logic for `self.reserved[item] = ...`**
If key doesn't exist, `get` returns 0. Sets to `units`.
If key exists, adds `units`.
Seems fine.

**Checking `add` logic**
`self.stock[item] = self.stock.get(item, 0) + units`
If key doesn't exist, sets to `units`.
If key exists, adds.
Seems fine.

**Checking `available` logic**
`self.stock.get(item, 0) - self.reserved.get(item, 0)`
If item not in stock, 0. If not reserved, 0.
If item in stock but not reserved, returns stock count.
If item reserved but not in stock? Impossible by logic (stock >= reserved).
But if it happened, returns negative.
Docstring says "0 for an item never seen".
If item seen in reserved but not stock?
Maybe if `ship` logic was buggy or manual manipulation.
But `available` handles missing keys gracefully with `.get(..., 0)`.

**Checking `report` logic**
`sorted(self.stock)`
If `self.stock` is empty, returns empty list.
If `self.stock` has items, sorts keys.
Returns list of tuples.
Seems fine.

**Refining the Fix for `__init__`**
Is `stock.copy()` the best way?
If `stock` is the default `{}`, `stock` is a reference to the module-level dict.
Calling `.copy()` on it creates a new dict.
This is safe.
However, some linters might complain about mutable default arguments.
But the prompt asks to fix the bug and keep the signature.
Changing signature to `stock=None` is the "proper" fix, but might violate "keeping signature".
Let's check if there is any interpretation where `stock={}` is acceptable.
If I change the body to:
```python
    def __init__(self, stock={}):
        self.stock = dict(stock)
        self.reserved = {}
```
`dict(stock)` works for any iterable of pairs, or a dict.
If `stock` is `{}`, `dict({})` is `{}`.
If `stock` is passed dict, `dict(stock)` creates a new dict.
This is slightly more robust than `.copy()` if `stock` is not a dict (though docstring says it is).
But `.copy()` is specific to dict. `dict()` constructor is more general.
However, `dict({})` creates a new dict.
Is there any difference?
`{}.copy()` -> `{}`.
`dict({})` -> `{}`.
If `stock` is `{'a': 1}`.
`{'a': 1}.copy()` -> `{'a': 1}`.
`dict({'a': 1})` -> `{'a': 1}`.
Both work. `dict()` is safer if `stock` is a subclass of dict or something, but `.copy()` is faster.
Given the docstring says "copy of the dict", `.copy()` is semantically closer.
But `dict(stock)` is the standard way to copy a dict if you aren't sure it has a copy method (though dicts do).
Actually, `dict(stock)` is safer if `stock` is `None`? No, `dict(None)` fails.
But `stock` defaults to `{}`, so it's never `None` unless passed explicitly.
I'll stick with `stock.copy()` or `dict(stock)`. `stock.copy()` is explicit about copying.
Wait, if `stock` is the default `{}`, `stock` is the object.
If I do `self.stock = stock.copy()`, I am calling the method on the default object.
This is perfectly fine.

**Let's check the constraint "keeping every name and signature" again.**
If I change `stock={}` to `stock=None`, I change the signature.
If I keep `stock={}`, I must fix the body.
The body fix `self.stock = stock.copy()` works.

**Let's check the second bug again.**
`if self.available(item) > units:`
User report: "order for the last 8 units ... refused although exactly 8 are available".
If available is 8, units is 8. `8 > 8` is False.
Fix: `>=`.

**Are there any other bugs?**
Let's trace `ship` carefully.
`self.release(item, units)`
`self.stock[item] -= units`
If `self.stock[item]` is not present?
As analyzed, if `units` > 0, `reserved` > 0, so `stock` > 0.
So key exists.
Wait, what if `stock` was initialized with an item that has 0 units?
`Inventory({'a': 0})`?
Docstring: "Inventory(stock) starts from a copy of the dict `stock` (item -> units)".
It doesn't say units must be positive.
If `stock` has `{'a': 0}`.
`self.stock` = `{'a': 0}`.
`reserve('a', 1)` -> `available` = 0 - 0 = 0. Fails.
`ship('a', 1)` -> `release` fails.
So 0 units in stock is handled.
What if `stock` has `{'a': 5}`.
`reserve('a', 5)`. `available` = 5. `5 >= 5` True.
`reserved` = 5.
`ship('a', 5)`.
`release('a', 5)`. `held` = 5. `units` = 5. `units == held`. `del reserved['a']`.
`self.stock['a'] -= 5` -> 0.
`if self.stock['a'] == 0: del self.stock['a']`.
Stock becomes empty.
Seems correct.

**What about `add` with negative units?**
`if units <= 0: raise ValueError`.
Handled.

**What about `reserve` with negative units?**
`if units <= 0: raise ValueError`.
Handled.

**What about `release` with negative units?**
Docstring: "Cancels `units` units...". Doesn't explicitly restrict negative, but logic:
`held = ...`
`if units > held:`
If `units` is negative, `units > held` (where held >= 0) is False.
`if units == held:` False.
`else: self.reserved[item] = held - units`.
If `units` is -5, `held` is 10. `reserved` becomes 15.
So `release` with negative units increases reservation.
Is this a bug?
Docstring doesn't say "ValueError if units <= 0" for release.
But logically, releasing negative units means adding to reservation?
Maybe. But usually units should be positive.
However, the bug report doesn't mention this.
The bug report mentions:
1. Sharing state between empty inventories.
2. Refusing exact amount in reserve.

I should focus on these.

**Code Construction**

```python
class Inventory:
    """Stock of one warehouse: units on hand per item, and units reserved for open orders.

    Inventory() starts empty; Inventory(stock) starts from a copy of the dict `stock`
    (item -> units). The caller's dict is never changed and two inventories never share state.
    """

    def __init__(self, stock={}):
        # Fix: Use .copy() to ensure each instance has its own dictionary,
        # preventing shared state between instances and protecting the caller's dict.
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
        # Fix: Change > to >= to allow reserving exactly the available amount.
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

**Double check the `stock.copy()` behavior with the default argument.**
In Python:
```python
def foo(x={}):
    x['a'] = 1
    return x

print(foo()) # {'a': 1}
print(foo()) # {'a': 1, 'a': 1} -> {'a': 1} ? No, dict keys are unique.
# Wait, x['a'] = 1 sets key 'a' to 1.
# First call: x is {}. x['a'] = 1. x is {'a': 1}. Returns {'a': 1}.
# Second call: x is the SAME dict {'a': 1}. x['a'] = 1. x is {'a': 1}. Returns {'a': 1}.
# Wait, if I do x['b'] = 2?
```
Let's trace carefully.
Default dict is created once.
Call 1: `stock` refers to default dict `{}`. `self.stock = stock.copy()` creates NEW dict `{}`. `self.stock` is new.
Call 2: `stock` refers to default dict `{}`. `self.stock = stock.copy()` creates NEW dict `{}`. `self.stock` is new.
They are distinct.
Wait, if I didn't copy?
Call 1: `self.stock` = default dict.
Call 2: `self.stock` = default dict.
They share.
So `stock.copy()` fixes it.

Wait, if I modify `self.stock` in Call 1?
`self.stock['a'] = 1`.
Default dict is untouched.
Call 2: `self.stock` is a new copy of default dict (empty).
So Call 2 sees empty stock.
Correct.

What if I pass a dict?
`Inventory({'a': 1})`.
`stock` refers to passed dict.
`self.stock = stock.copy()` creates new dict `{'a': 1}`.
Caller's dict `{'a': 1}` is untouched.
If caller modifies passed dict later, `self.stock` is unaffected.
Correct.

**Is `stock.copy()` available in Python 2?**
Yes.
**Is it available in Python 3?**
Yes.

**Is there any other interpretation of "keeping signature"?**
Maybe the user wants me to change the default to `None`?
"keeping every name and signature" usually means the function definition line `def __init__(self, stock={})` should remain exactly as is.
If I change it to `def __init__(self, stock=None):`, I am changing the signature.
So I will stick to `stock.copy()`.

**One detail:**
The docstring says `Inventory(stock)` starts from a copy.
If I use `stock.copy()`, it does exactly that.

**Another detail:**
The docstring says "The caller's dict is never changed".
If I used `self.stock = stock`, and the caller did `inv.stock['x'] = 1`, the caller's dict would change.
With `stock.copy()`, `self.stock` is a separate object. Modifying `self.stock` does not affect caller's dict.
So this requirement is met.

**Final check on `reserve` logic fix.**
Original: `if self.available(item) > units:`
Fix: `if self.available(item) >= units:`
This allows reserving exactly the available amount.
Example: Available 8, Request 8. `8 >= 8` is True. Reserves 8.
Example: Available 8, Request 9. `8 >= 9` is False. Returns False.
Correct.

**Final check on `ship` logic.**
`self.stock[item] -= units`
If `self.stock` is a dict, this works.
Is it possible `self.stock` is not a dict?
Initialized as `stock.copy()`. `stock` is dict (default or passed). Copy is dict.
Methods modify it.
Seems robust.

**One potential issue:**
`self.stock[item] -= units`
If `self.stock[item]` is not an integer?
Docstring implies units are integers.
If it's a float, it works.
If it's a string, TypeError.
But we assume valid input types based on context.

**One potential issue:**
`self.reserved[item] = self.reserved.get(item, 0) + units`
If `units` is not int?
Same assumption.

**One potential issue:**
`self.stock.get(item, 0)`
If `self.stock` values are not numbers?
Same assumption.

**Conclusion:**
The two bugs are:
1.  Mutable default argument causing shared state (and reference assignment).
2.  Off-by-one error in `reserve` comparison (`>` vs `>=`).

I will apply these fixes.

```python
class Inventory:
    """Stock of one warehouse: units on hand per item, and units reserved for open orders.

    Inventory() starts empty; Inventory(stock) starts from a copy of the dict `stock`
    (item -> units). The caller's dict is never changed and two inventories never share state.
    """

    def __init__(self, stock={}):
        # Fix 1: Copy the stock dictionary to avoid sharing state between instances
        # and to prevent modification of the caller's dictionary.
        # Using stock.copy() handles both the default empty dict case and passed dicts.
        self