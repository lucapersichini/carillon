The user wants a Python class `TTLStore` that implements a key-value store with expiration times.
Key constraints:
1.  **No system clock**: Time is passed explicitly as `now` to methods.
2.  **Time monotonicity**: Successive calls never go back in time (though the class doesn't need to enforce this, it's a guarantee from the caller).
3.  **State**: Separate instances are independent.
4.  **Methods**:
    *   `__init__()`: Empty store.
    *   `put(key, value, now, ttl)`: Stores value. `ttl` > 0 required. If `ttl` <= 0, raise `ValueError` and do nothing. Replaces existing entry.
    *   `get(key, now)`: Returns value if live at `now` (i.e., `now < expiry`). Else `KeyError`.
    *   `ttl_left(key, now)`: Returns `expiry - now` if live. Else `KeyError`.
    *   `live_count(now)`: Count of entries where `now < expiry`.
    *   `purge(now)`: Remove expired entries (`expiry <= now`), return count of removed items.
5.  **Side effects**: Only `put` and `purge` modify the store. `get`, `ttl_left`, `live_count` are read-only (conceptually, though they might trigger logic, but the prompt says "never delete or modify an entry, even an expired one").

**Data Structure**:
A dictionary mapping `key` to a tuple or object containing `(value, expiry_time)` seems appropriate.
Let's store: `{key: (value, expiry_time)}`.
`expiry_time` = `now` + `ttl` at the moment of insertion.

**Implementation Details**:

*   `__init__`: `self._data = {}`
*   `put(key, value, now, ttl)`:
    *   Check `ttl > 0`. If not, `ValueError`.
    *   Calculate `expiry = now + ttl`.
    *   Store `self._data[key] = (value, expiry)`.
    *   Note: "replacing any earlier entry". Standard dict assignment does this.
    *   Note: "nothing changes" if `ttl <= 0`.
*   `get(key, now)`:
    *   Check if `key` in `self._data`. If not, `KeyError`.
    *   Retrieve `(value, expiry)`.
    *   Check if `now < expiry`.
    *   If expired (`now >= expiry`), raise `KeyError`.
    *   Else return `value`.
    *   Constraint check: "never delete or modify". Just reading.
*   `ttl_left(key, now)`:
    *   Check if `key` in `self._data`. If not, `KeyError`.
    *   Retrieve `(value, expiry)`.
    *   Check if `now < expiry`.
    *   If expired, `KeyError`.
    *   Else return `expiry - now`.
*   `live_count(now)`:
    *   Iterate over items.
    *   Count those where `now < expiry`.
    *   Return count.
*   `purge(now)`:
    *   Identify keys where `now >= expiry`.
    *   Delete them from `self._data`.
    *   Return count of deleted keys.
    *   Note: Iterating over a dict while modifying it is tricky. Need to collect keys to delete first.

**Edge Cases**:
*   `ttl` exactly 0: Raise `ValueError`.
*   `ttl` negative: Raise `ValueError`.
*   `now` equals `expiry`: Expired. (Prompt says "live at the times t with t < now + ttl", so `t < expiry`. If `now == expiry`, not live).
*   `key` not found: `KeyError`.
*   `purge` on empty store: returns 0.
*   `purge` removing everything: returns len.

**Refining `put` logic**:
The prompt says: "Raise ValueError if ttl <= 0; then nothing changes (an earlier entry for the key stays as it was)."
This implies the check must happen before modifying the dictionary.

**Refining `purge` logic**:
We need to remove entries where `expiry <= now`.
Using a list comprehension or generator to find keys to delete is safe.

**Code Structure**:

```python
class TTLStore:
    def __init__(self):
        self._store = {}  # key -> (value, expiry_time)

    def put(self, key, value, now, ttl):
        if ttl <= 0:
            raise ValueError("ttl must be positive")
        expiry = now + ttl
        self._store[key] = (value, expiry)

    def get(self, key, now):
        if key not in self._store:
            raise KeyError(key)
        value, expiry = self._store[key]
        if now >= expiry:
            raise KeyError(key)
        return value

    def ttl_left(self, key, now):
        if key not in self._store:
            raise KeyError(key)
        value, expiry = self._store[key]
        if now >= expiry:
            raise KeyError(key)
        return expiry - now

    def live_count(self, now):
        count = 0
        for value, expiry in self._store.values():
            if now < expiry:
                count += 1
        return count

    def purge(self, now):
        # Collect keys to remove
        keys_to_remove = [
            key for key, (value, expiry) in self._store.items()
            if now >= expiry
        ]
        for key in keys_to_remove:
            del self._store[key]
        return len(keys_to_remove)
```

**Checking constraints**:
1.  `TTLStore()` creates empty store. Yes.
2.  `put`:
    *   Stores value. Yes.
    *   Replaces earlier entry. Yes (dict overwrite).
    *   Live at `t < now + ttl`. Yes (stored `expiry = now + ttl`, check `now < expiry`).
    *   Expired from `now + ttl`. Yes.
    *   Raise ValueError if `ttl <= 0`. Yes.
    *   Nothing changes if error. Yes (check before assignment).
3.  `get`:
    *   Returns value if live. Yes.
    *   Else KeyError. Yes.
    *   No modification. Yes.
4.  `ttl_left`:
    *   Returns expiry - now. Yes.
    *   KeyError if no live entry. Yes.
    *   No modification. Yes.
5.  `live_count`:
    *   Count live entries. Yes.
    *   No modification. Yes.
6.  `purge`:
    *   Deletes expired entries. Yes.
    *   Returns count. Yes.

**Corner cases**:
*   `key` in store but expired. `get` raises KeyError. `ttl_left` raises KeyError. `live_count` doesn't count it. `purge` removes it. Correct.
*   `key` not in store. `get` raises KeyError. `ttl_left` raises KeyError. Correct.
*   `ttl` check. Correct.

**Optimization**:
`live_count` iterates all items. For a simple store, this is O(N). Given the constraints and "standard library only", this is acceptable. No complex indexing required unless specified, and usually simple dict is expected for this type of interview-style question.

**One detail**: `ttl_left` return type. "time the key's live entry has left". Since inputs are int/float, output is int/float. `expiry - now` handles this correctly.

**Variable naming**:
Internal storage `self._data` or `self._store`.
Tuple unpacking `(value, expiry)`.

Let's double check the `put` logic regarding "nothing changes".
If `ttl <= 0`, we raise `ValueError`. The prompt says "then nothing changes".
In Python, if an exception is raised inside a function, the state remains as it was before the call. Since the check is before the assignment, this is satisfied.

Let's double check `purge` logic.
If `now` is passed, we remove items where `expiry <= now`.
Wait, prompt says: "expired from time now + ttl on".
So if `expiry = T`, it is live for `t < T`. It is expired at `t >= T`.
So `purge(now)` should remove entries where `expiry <= now`.
My logic: `if now >= expiry`. Yes, that matches `expiry <= now`.

Let's check `get` logic.
"returns the value ... if it is live at now".
Live means `now < expiry`.
So if `now >= expiry`, it's not live -> KeyError.
My logic: `if now >= expiry: raise KeyError`. Yes.

Let's check `ttl_left` logic.
"returns the time the key's live entry has left".
If live, `expiry - now`.
If not live, KeyError.
My logic matches.

Let's check `live_count` logic.
"number of entries live at now".
Count items where `now < expiry`.
My logic matches.

**Code refinement**:
Using `dict.items()` is slightly cleaner.

```python
class TTLStore:
    def __init__(self):
        self._data = {}

    def put(self, key, value, now, ttl):
        if ttl <= 0:
            raise ValueError("ttl must be strictly positive")
        self._data[key] = (value, now + ttl)

    def get(self, key, now):
        if key not in self._data:
            raise KeyError(key)
        value, expiry = self._data[key]
        if now >= expiry:
            raise KeyError(key)
        return value

    def ttl_left(self, key, now):
        if key not in self._data:
            raise KeyError(key)
        value, expiry = self._data[key]
        if now >= expiry:
            raise KeyError(key)
        return expiry - now

    def live_count(self, now):
        count = 0
        for value, expiry in self._data.values():
            if now < expiry:
                count += 1
        return count

    def purge(self, now):
        # Identify expired keys
        expired_keys = [k for k, (v, exp) in self._data.items() if now >= exp]
        # Remove them
        for k in expired_keys:
            del self._data[k]
        return len(expired_keys)
```

Is there any ambiguity about "live at the times t with t < now + ttl"?
If `now + ttl` is the expiry time $E$.
Live if $t < E$.
At time $t=E$, it is expired.
So `get(key, E)` should fail. `now >= expiry` check handles this (since `now` is `E`, `E >= E` is true).
Correct.

Is there any ambiguity about `ttl` being 0?
"Raise ValueError if ttl <= 0".
Handled.

Is there any ambiguity about `purge` returning count?
"returns how many it deleted".
Handled.

Is there any ambiguity about `live_count`?
"returns the number of entries live at now".
Handled.

Is there any ambiguity about `get` raising KeyError?
"otherwise (no entry, or expired) raises KeyError".
Handled.

Is there any ambiguity about `ttl_left` raising KeyError?
"raises KeyError if the key has no entry live at now".
Handled.

One small detail: `ttl_left` returns `expiry - now`.
If `now` is float and `expiry` is float, result is float.
If `now` is int and `expiry` is int (since `now` passed to put was int), result is int.
Wait, `put` receives `now`. If `now` is float, `expiry` is float.
So types are preserved.

One potential issue: `purge` modifies the store.
"Only put and purge change the store".
My `purge` modifies `self._data`. Correct.
`get`, `ttl_left`, `live_count` do not modify `self._data`. Correct.

One specific constraint: "never reads a clock".
I am not using `time.time()` or `datetime.now()`. I use the `now` argument. Correct.

One specific constraint: "successive calls never go back in time".
This is a guarantee from the caller, I don't need to enforce it, but my logic assumes `now` is consistent. Even if it went back, the logic `now < expiry` would just treat old times as valid if expiry is far in future, or invalid if expiry passed. But the prompt guarantees monotonicity, so we don't need to worry about weird state transitions caused by time travel.

The class name must be `TTLStore`.
Methods must match signatures.

Signatures:
`put(key, value, now, ttl) -> None`
`get(key, now)` -> value
`ttl_left(key, now)` -> int/float
`live_count(now) -> int`
`purge(now) -> int`

My signatures match.

Let's double check the `put` error handling.
"Raise ValueError if ttl <= 0; then nothing changes".
If I put the check inside, and it raises, the dict assignment line is skipped.
If `key` existed before, it stays.
If `key` didn't exist, it stays non-existent.
This is correct.

Let's check `purge` implementation efficiency.
Iterating items to find keys, then deleting.
If `self._data` is large, this is O(N).
Is there a better way?
Maybe store keys in a separate set? No, need to check expiry time.
Maybe lazy deletion? No, `purge` is explicit.
Maybe a heap? Overkill for "standard library" simple implementation unless N is huge.
Given the prompt doesn't specify performance constraints, O(N) is fine.

Let's verify the `KeyError` type.
Python's `KeyError` usually takes the key as an argument or is empty.
`raise KeyError(key)` is standard.
The prompt just says "raises KeyError".

Let's verify `ValueError`.
Prompt says "Raise ValueError".
Standard.

Let's verify `live_count` behavior for expired items.
"returns the number of entries live at now".
Expired items are not live.
So they should not be counted.
My code: `if now < expiry: count += 1`.
If `now >= expiry`, condition fails, count doesn't increment.
Correct.

Let's verify `ttl_left` behavior for expired items.
"raises KeyError if the key has no entry live at now".
My code checks `if now >= expiry: raise KeyError`.
Correct.

Let's verify `get` behavior for expired items.
"otherwise (no entry, or expired) raises KeyError".
My code checks `if now >= expiry: raise KeyError`.
Correct.

Let's verify `purge` behavior.
"deletes every entry that is expired at now".
Expired means `expiry <= now`.
My code checks `if now >= exp`.
Correct.

Let's verify `put` replacing.
"replacing any earlier entry for that key".
Dict assignment `self._data[key] = ...` replaces the value at `key`.
Correct.

Let's verify `put` ttl constraint.
"ttl <= 0" -> ValueError.
Correct.

Let's verify `put` ttl constraint timing.
"then nothing changes".
Since check is first, if it raises, assignment is skipped.
Correct.

One edge case: `key` is not hashable?
Prompt says "key (any hashable)". So we assume valid keys.

One edge case: `value` is None?
Prompt says "value (any object, None included)".
Dict handles `None` fine.

One edge case: `now` is float?
Handled.

One edge case: `ttl` is float?
Handled.

One edge case: `ttl` is very large?
Handled.

One edge case: `now` is very large?
Handled.

Is there any requirement to handle `ttl` being a float?
"ttl (any hashable)" - wait, `ttl` is not a key, it's a duration.
Prompt: "put(key, value, now, ttl)". `ttl` is a duration.
Usually numbers.
"ttl <= 0" check works for floats too.

One subtle point:
`put` signature: `put(key, value, now, ttl)`.
If `ttl` is float, `now + ttl` is float.
If `now` is int, `now + ttl` is float.
Comparison `now < expiry` works for mixed types.

Wait, `ttl_left` returns `expiry - now`.
If `expiry` is float and `now` is int, result is float.
If `expiry` is int and `now` is float, result is float.
Seems robust.

Let's write the code clearly.

```python
class TTLStore:
    def __init__(self):
        self._store = {}

    def put(self, key, value, now, ttl):
        if ttl <= 0:
            raise ValueError("ttl must be positive")
        self._store[key] = (value, now + ttl)

    def get(self, key, now):
        if key not in self._store:
            raise KeyError(key)
        value, expiry = self._store[key]
        if now >= expiry:
            raise KeyError(key)
        return value

    def ttl_left(self, key, now):
        if key not in self._store:
            raise KeyError(key)
        value, expiry = self._store[key]
        if now >= expiry:
            raise KeyError(key)
        return expiry - now

    def live_count(self, now):
        count = 0
        for value, expiry in self._store.values():
            if now < expiry:
                count += 1
        return count

    def purge(self, now):
        expired_keys = [key for key, (value, expiry) in self._store.items() if now >= expiry]
        for key in expired_keys:
            del self._store[key]
        return len(expired_keys)
```

Wait, `ttl_left` return type.
Prompt: "returns the time the key's live entry has left".
If `now` is int and `ttl` is int, `expiry` is int. `expiry - now` is int.
If `now` is float, `expiry` is float. Result float.
Seems correct.

Check `purge` return type.
"returns how many it deleted".
`len(list)` is int.
Correct.

Check `live_count` return type.
"returns the number of entries".
`int`.
Correct.

Check `put` return type.
"-> None".
Implicitly returns None.
Correct.

Check `get` return type.
"value".
Correct.

Double check the prompt requirement: "Only `put` and `purge` change the store".
My `get`, `ttl_left`, `live_count` only read `self._store`.
My `purge` writes (deletes) to `self._store`.
My `put` writes (inserts/updates) to `self._store`.
Correct.

Double check "successive calls never go back in time".
This is a precondition, not a constraint on implementation logic, but good to know.

Double check "Separate stores share nothing".
`self._store` is instance attribute.
Correct.

One detail: `KeyError` vs `KeyError(key)`.
Python's `KeyError` can be instantiated with the key.
`raise KeyError(key)` is the standard way to provide context, though `raise KeyError` works too.
I'll stick to `raise KeyError(key)` as it's more informative, but `raise KeyError` is also fine.
Actually, if I just do `raise KeyError`, it might lose the key info in some contexts, but usually it's fine.
However, `raise KeyError(key)` is safer.
Wait, if `key` is not hashable? But keys are hashable.
If `key` is a complex object, printing it might be slow, but that's not an issue.
I will use `raise KeyError(key)`.

Wait, in `get` and `ttl_left`, if key is missing, `KeyError` is raised.
If key is present but expired, `KeyError` is raised.
The prompt doesn't distinguish between "missing" and "expired" for `get`/`ttl_left`, just "raises KeyError".
So same exception type is fine.

One final check on `purge`.
If I iterate `self._store.items()` and delete inside the loop, it raises RuntimeError.
I used a list comprehension to collect keys first: `expired_keys = [...]`.
Then loop `expired_keys` and delete.
This is safe.

Wait, `self._store.items()` returns a view in Python 3.
Iterating over it while modifying the dict is not allowed.
But I am not iterating over the dict directly in the deletion loop.
I created a list `expired_keys` first. That list is independent of the dict structure changes.
So it is safe.

Let's refine the code to be clean.

```python
class TTLStore:
    def __init__(self):
        self._data = {}

    def put(self, key, value, now, ttl):
        if ttl <= 0:
            raise ValueError("ttl must be positive")
        self._data[key] = (value, now + ttl)

    def get(self, key, now):
        if key not in self._data:
            raise KeyError(key)
        value, expiry = self._data[key]
        if now >= expiry:
            raise KeyError(key)
        return value

    def ttl_left(self, key, now):
        if key not in self._data:
            raise KeyError(key)
        value, expiry = self._data[key]
        if now >= expiry:
            raise KeyError(key)
        return expiry - now

    def live_count(self, now):
        count = 0
        for value, expiry in self._data.values():
            if now < expiry:
                count += 1
        return count

    def purge(self, now):
        # Find keys that have expired (expiry <= now)
        to_remove = [k for k, (v, exp) in self._data.items() if now >= exp]
        for k in to_remove:
            del self._data[k]
        return len(to_remove)
```

Wait, `ttl_left` return.
If `now` is int and `ttl` is int, `expiry` is int. `expiry - now` is int.
If `now` is float, `expiry` is float.
Is it possible `expiry` is int but `now` is float?
If `put` called with `now=10.5`, `ttl=5`, `expiry=15.5`.
If `put` called with `now=10`, `ttl=5`, `expiry=15`.
Then `ttl_left` with `now=10.5` on the second one?
`15 - 10.5 = 4.5`.
Result is float.
Seems correct.

What about `live_count`?
If `now` is float, comparison `now < expiry` works correctly.

Is there any constraint on `value` type? "any object".
Tuple `(value, expiry)` stores it. No issue.

Is there any constraint on `key` type? "any hashable".
Dict handles it.

What if `key` is an integer?
`self._data[1]` works.

What if `key` is a tuple?
`self._data[(1, 2)]` works.

What if `key` is a list?
Not hashable, won't be passed as key based on prompt.

Looks solid.

One small thing: `ValueError` message.
Prompt doesn't specify message content. "Raise ValueError" is enough.
I'll keep it generic or omit message, but adding a message is good practice.
Actually, just `raise ValueError` is sufficient and safe.
I'll stick to `raise ValueError` or with message. It doesn't matter.

Let's double check the `put` logic again.
"replacing any earlier entry for that key".
If key exists, `self._data[key] = ...` overwrites the tuple.
The old value is lost.
This is correct.

"nothing changes (an earlier entry for the key stays as it was)" if `ttl <= 0`.
If `ttl <= 0`, we raise before assignment.
So if key existed, it stays.
If key didn't exist, it stays absent.
Correct.

Final check on imports.
"standard library only".
I am not importing anything.
So no imports needed.

The solution seems complete.

```python
class TTLStore:
    def __init__(self):
        self._store = {}

    def put(self, key, value, now, ttl):
        if ttl <= 0:
            raise ValueError("ttl must be positive")
        self._store[key] = (value, now + ttl)

    def get(self, key, now):
        if key not in self._store:
            raise KeyError(key)
        value, expiry = self._store[key]
        if now >= expiry:
            raise KeyError(key)
        return value

    def ttl_left(self, key, now):
        if key not in self._store:
            raise KeyError(key)
        value, expiry = self._store[key]
        if now >= expiry:
            raise KeyError(key)
        return expiry - now

    def live_count(self, now):
        count = 0
        for value, expiry in self._store.values():
            if now < expiry:
                count += 1
        return count

    def purge(self, now):
        expired_keys = [key for key, (value, expiry) in self._store.items() if now >= expiry]
        for key in expired_keys:
            del self._store[key]
        return len(expired_keys)
```
I'll remove the string from ValueError to be concise, or keep it. It doesn't hurt.
I'll keep it simple.

Wait, `ttl_left` return type check.
If `now` is int, `expiry` is int (assuming `ttl` int), result int.
If `now` is float, `expiry` is float, result float.
If mixed?
If `put(now=10, ttl=5)` -> expiry 15.
`ttl_left(now=10.5)` -> 15 - 10.5 = 4.5.
Correct.

Wait, if `put(now=10.5, ttl=5)` -> expiry 15.5.
`ttl_left(now=10)` -> 15.5 - 10 = 5.5.
Correct.

One detail: `ttl` could be float.
`put(now=10, ttl=5.5)` -> expiry 15.5.
`ttl_left(now=10)` -> 5.5.
Correct.

The prompt says "now (an int or a float)".
It doesn't restrict `ttl` type, but mathematically it must be a number.
If `ttl` is not a number, `now + ttl` might fail or behave weirdly, but we assume valid inputs as per "value (any object)" but `ttl` is implicitly a duration.
Actually, prompt doesn't specify `ttl` type constraints other than comparison.
But `now + ttl` implies numeric.
I'll assume valid inputs.

One logic check:
`purge` removes entries where `now >= expiry`.
If `now == expiry`, entry is expired.
Prompt: "live at the times t with t < now + ttl".
If current time is `now`, entry was put at `t_put` with ttl `T`.
Expiry `E = t_put + T`.
Live if `now < E`.
Expired if `now >= E`.
My code: `if now >= expiry: raise KeyError` (for get/ttl_left) and `if now >= expiry: purge`.
Consistent.

Wait, `purge` logic:
"deletes every entry that is expired at now".
If `now == expiry`, it is expired.
My code `now >= expiry` covers it.
Consistent.

Wait, `live_count` logic:
"number of entries live at now".
Live if `now < expiry`.
My code `if now < expiry: count += 1`.
Consistent.

Wait, `get` logic:
"returns the value ... if it is live at now".
Live if `now < expiry`.
My code `if now >= expiry: raise KeyError`.
Consistent.

Wait, `ttl_left` logic:
"returns the time ... has left".
If live, `expiry - now`.
My code returns `expiry - now` if `now < expiry`.
Consistent.

Everything looks consistent.

One potential "gotcha":
The prompt says "successive calls never go back in time".
Does this affect anything?
Maybe if `now` goes back, an entry that was expired might become live?
Example:
1. `put("a", 1, 10, 5)` -> expires at 15.
2. `get("a", 16)` -> KeyError (expired).
3. `get("a", 14)` -> returns 1 (if time went back).
But prompt guarantees time never goes back. So this case won't happen.
My code handles it correctly anyway (state is static based on expiry time).

Another check:
"Separate stores share nothing".
Instance variables are independent.
Correct.

Final code structure.

```python
class TTLStore:
    def __init__(self):
        self._store = {}

    def put(self, key, value, now, ttl):
        if ttl <= 0:
            raise ValueError("ttl must be positive")
        self._store[key] = (value, now + ttl)

    def get(self, key, now):
        if key not in self._store:
            raise KeyError(key)
        value, expiry = self._store[key]
        if now >= expiry:
            raise KeyError(key)
        return value

    def ttl_left(self, key, now):
        if key not in self._store:
            raise KeyError(key)
        value, expiry = self._store[key]
        if now >= expiry:
            raise KeyError(key)
        return expiry - now

    def live_count(self, now):
        count = 0
        for value, expiry in self._store.values():
            if now < expiry:
                count += 1
        return count

    def purge(self, now):
        expired_keys = [key for key, (value, expiry) in self._store.items() if now >= expiry]
        for key in expired_keys:
            del self._store[key]
        return len(expired_keys)
```

I will condense the logic slightly for readability but keep it clear.
Using `self._data` might be slightly more standard naming than `self._store` but it doesn't matter.
I'll use `self._data`.

Wait, `ttl_left` return value.
If `now` is int, `expiry` is int (assuming int inputs), result is int.
If `now` is float, result float.
Is it possible to have mixed types?
If `put` used `now=10` (int), `ttl=5` (int), `expiry=15` (int).
If caller calls `ttl_left(key, 10.5)`.
`15 - 10.5 = 4.5`.
Is this allowed?
Prompt says `now` is int or float.
It doesn't restrict types of arguments to methods to be consistent with previous calls, but logically `now` represents current time.
If `now` changes type, it's fine mathematically.
However, usually `now` type is consistent.
Regardless, Python handles mixed arithmetic.

One check: `ttl` parameter in `put`.
Prompt: `put(key, value, now, ttl) -> None`.
Doesn't specify type of `ttl`.
But `ttl <= 0` check implies numeric.
And `now + ttl` implies numeric.
So `ttl` must be numeric.

One check: `value` parameter.
"any object, None included".
My code stores it in tuple.
No issue.

One check: `key` parameter.
"any hashable".
Dict key.
No issue.

One check: `get` return.
"value".
My code returns `value`.
No issue.

One check: `ttl_left` return.
"time ... has left".
My code returns `expiry - now`.
No issue.

One check: `live_count` return.
"int".
My code returns `int`.
No issue.

One check: `purge` return.
"int".
My code returns `int`.
No issue.

Looks good.

One final check on `purge` implementation.
`expired_keys = [key for key, (value, expiry) in self._data.items() if now >= expiry]`
If `self._data` is empty, list is empty. Loop doesn't run. Returns 0.
Correct.
If `self._data` has items, checks expiry.
Correct.

Is it faster to iterate values?
`self._data.items()` yields `(key, (value, expiry))`.
Unpacking `key, (value, expiry)` is correct.
Wait, `self._data` stores `key -> (value, expiry)`.
So `items()` yields `key -> (value, expiry)`.
Unpacking `key, (value, expiry)` works?
`for key, (value, expiry) in self._data.items():`
Yes, this is valid Python syntax.
Alternatively `for key, val_and_exp in self._data.items(): value, expiry = val_and_exp`.
The tuple unpacking in loop is cleaner.

Wait, `self._data.values()` yields `(value, expiry)`.
`for value, expiry in self._data.values():`
This is also valid.
I used this in `live_count`.
In `purge` I used `items()` to get key.
This is correct.

Let's double check the syntax `for key, (value, expiry) in self._data.items():`.
Yes, this is valid in Python 3.

I'm ready.

```python
class TTLStore:
    def __init__(self):
        self._data = {}

    def put(self, key, value, now, ttl):
        if ttl <= 0:
            raise ValueError("ttl must be positive")
        self._data[key] = (value, now + ttl)

    def get(self, key, now):
        if key not in self._data:
            raise KeyError(key)
        value, expiry = self._data[key]
        if now >= expiry:
            raise KeyError(key)
        return value

    def ttl_left(self, key, now):
        if key not in self._data:
            raise KeyError(key)
        value, expiry = self._data[key]
        if now >= expiry:
            raise KeyError(key)
        return expiry - now

    def live_count(self, now):
        count = 0
        for value, expiry in self._data.values():
            if now < expiry:
                count += 1
        return count

    def purge(self, now):
        expired_keys = [key for key, (value, expiry) in self._data.items() if now >= expiry]
        for key in expired_keys:
            del self._data[key]
        return len(expired_keys)
```
I will remove the comment in purge to keep it clean, or keep it. It's fine.
Actually, I'll remove comments to keep it concise as requested "complete solution".

Wait, "Reply with the complete solution in one ```python code block".
I will provide the class definition.

One