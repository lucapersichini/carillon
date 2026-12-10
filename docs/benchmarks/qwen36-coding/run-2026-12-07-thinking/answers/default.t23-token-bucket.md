Here's a thinking process:

1.  **Understand the Goal**: The user wants a Python class `RateLimiter` implementing a per-key token-bucket rate limiter with an optional global bucket. It uses an injected `clock()` function instead of real time. It must handle specific constraints, methods, and error conditions.

2.  **Key Requirements**:
   - **Constructor**: `RateLimiter(capacity: float, rate: float, clock, global_capacity: float | None = None, global_rate: float | None = None)`
     - `capacity > 0`, `rate > 0` → else `ValueError`
     - `global_capacity` and `global_rate` must be both `None` or both `> 0` → else `ValueError`
   - **Buckets**:
     - Per-key bucket: starts at `capacity` tokens when first used. Refills at `rate` tokens/sec, max `capacity`.
     - Global bucket (optional): starts at `global_capacity` tokens. Refills at `global_rate` tokens/sec, max `global_capacity`.
   - **Methods**:
     - `allow(key: str, cost: float = 1) -> bool`: Check if key bucket has `>= cost` AND global bucket (if exists) has `>= cost`. If yes, subtract `cost` from both, return `True`. Else, return `False`.
     - `wait_time(key: str, cost: float = 1) -> float`: Time until `allow(key, cost)` would succeed if no other operations happen. Returns 0.0 if already possible. Takes no tokens.
     - `tokens(key: str) -> float`: Current tokens in key's bucket. Returns `capacity` if key never used.
   - **Error Handling**:
     - `allow` and `wait_time` raise `ValueError` if `cost <= 0`, `cost > capacity`, or (if global exists) `cost > global_capacity`.
   - **Time Handling**:
     - Never reads real time. Uses `self.clock()`.
     - `clock()` never goes backwards.
     - Tolerance 1e-9 for comparisons (standard float handling, but I should be careful with precision).
   - **Constraints**: Standard library only, no example usage, no tests, no input/print at import.

3.  **Design Decisions**:
   - **State Storage**:
     - Need to store per-key state: last update time, current tokens.
     - Dictionary: `self._buckets: dict[str, dict]` or similar.
     - Global state: `self._global_last_time: float | None`, `self._global_tokens: float | None`.
     - Actually, since `clock()` is called frequently, I should store the last time each bucket was updated to calculate token refill accurately.
     - For a key: `{"last_time": float, "tokens": float}`
     - For global: `{"last_time": float, "tokens": float}` (if global exists)
   - **Refill Logic**:
     - When accessing a bucket, calculate elapsed time: `now = self.clock()`
     - `elapsed = now - last_time`
     - `new_tokens = min(capacity, current_tokens + elapsed * rate)`
     - Update `last_time = now`, `tokens = new_tokens`
     - This is standard token bucket implementation.
   - **Initialization**:
     - When a key is first used, its bucket starts at `capacity`.
     - Global bucket starts at `global_capacity` when first used? The problem says "holds global_capacity tokens at creation". I'll initialize it to `global_capacity` and set its last time to the current clock time when first accessed, or just set it up lazily.
     - Actually, it's safer to initialize global bucket state when the `RateLimiter` is created, but since `clock()` isn't called until methods are used, I should store `global_last_time = None` and set it to `clock()` on first access. Or just store `global_tokens = global_capacity` and `global_last_time = None`, and on first access, set `global_last_time = clock()`.
     - Wait, the problem says "holds global_capacity tokens at creation". I'll initialize it to `global_capacity` and set `global_last_time` to `None`. On first access, I'll set `global_last_time = self.clock()`.
     - Actually, it's simpler: store `global_tokens = global_capacity`, `global_last_time = None`. When first accessed, if `global_last_time is None`, set `global_last_time = self.clock()`.
     - Same for per-key buckets: store `tokens = capacity`, `last_time = None`. On first access, set `last_time = self.clock()`.
   - **Method Implementations**:
     - `allow(key, cost)`:
       - Validate cost.
       - Get current time `now = self.clock()`.
       - Update key bucket: refill tokens, update last_time.
       - Update global bucket if exists: refill tokens, update last_time.
       - Check if `key_tokens >= cost` and `global_tokens >= cost`.
       - If yes: `key_tokens -= cost`, `global_tokens -= cost`, save state, return True.
       - Else: save state (or don't change tokens), return False.
       - Wait, should I update the bucket state even if `allow` returns False? The problem says "if the key's bucket holds at least cost tokens and so does the global bucket (if any), take cost from each and return True. Otherwise take nothing from either bucket and return False." This implies tokens are only consumed on success. But refill should happen on every access to keep time accurate. So I'll refill first, then check, then consume if possible.
     - `wait_time(key, cost)`:
       - Validate cost.
       - Get current time `now = self.clock()`.
       - Calculate current tokens for key (refill logic).
       - Calculate current tokens for global (if exists).
       - If both have `>= cost`, return 0.0.
       - Else, calculate time needed to reach `cost` tokens for each.
       - For key: `needed = cost - current_key_tokens`. If `needed <= 0`, time = 0. Else, `time_key = needed / rate`.
       - For global: `needed = cost - current_global_tokens`. If `needed <= 0`, time = 0. Else, `time_global = needed / global_rate`.
       - Return `max(time_key, time_global)`.
       - Important: `wait_time` should not modify state. It just calculates based on current state and `now`.
     - `tokens(key)`:
       - Validate? The problem doesn't specify validation for `tokens`, but I'll just return current tokens after refill.
       - If key never used, return `capacity`.
       - Else, refill and return tokens.
   - **Precision/Tolerance**:
     - "Results are compared with a tolerance of 1e-9." This usually means the test framework uses `math.isclose` or similar. I don't need to implement tolerance myself, just ensure calculations are accurate. Using floats is fine.
   - **Edge Cases**:
     - `cost > capacity` or `cost > global_capacity` → ValueError.
     - `cost <= 0` → ValueError.
     - `clock()` never goes backwards, so `elapsed` is always `>= 0`.
     - What if `wait_time` is called before any `allow`? It should still work, calculating based on initial state.
     - Should `wait_time` update the bucket's `last_time`? No, it says "takes no tokens" and "if nothing else happened meanwhile". It's a read-only query. I should compute tokens without updating the stored `last_time`, or update it but it doesn't matter since no tokens are taken. Actually, to be safe, I'll compute tokens without modifying state, or just use the same refill logic but without saving `last_time`. Wait, if I don't save `last_time`, subsequent calls will recalculate from the original `last_time`, which is correct because no time has passed in reality. But `clock()` returns current time, so I should use `now = self.clock()` for calculations.
     - Let's refine the refill logic to be a helper method that doesn't modify state, or just inline it carefully.

4.  **Drafting - Step by Step**:

   ```python
   import math

   class RateLimiter:
       def __init__(self, capacity: float, rate: float, clock, global_capacity: float | None = None, global_rate: float | None = None):
           if capacity <= 0 or rate <= 0:
               raise ValueError("capacity and rate must both be > 0")
           if global_capacity is not None and global_rate is not None:
               if global_capacity <= 0 or global_rate <= 0:
                   raise ValueError("global_capacity and global_rate must be both None or both > 0")
           elif global_capacity is not None or global_rate is not None:
               raise ValueError("global_capacity and global_rate must be both None or both > 0")

           self.capacity = capacity
           self.rate = rate
           self.clock = clock
           self.has_global = global_capacity is not None
           self.global_capacity = global_capacity or 0.0
           self.global_rate = global_rate or 0.0

           # Per-key state: {key: {"last_time": float | None, "tokens": float}}
           self._buckets = {}
           # Global state
           self._global_last_time = None
           self._global_tokens = self.global_capacity
   ```

   Wait, `global_capacity` and `global_rate` validation: "must be both None (no global bucket) or both > 0, else ValueError."
   So:
   ```python
   if (global_capacity is None) != (global_rate is None):
       raise ValueError(...)
   if global_capacity is not None and (global_capacity <= 0 or global_rate <= 0):
       raise ValueError(...)
   ```
   That's cleaner.

   Helper for refill:
   ```python
   def _refill(self, tokens: float, last_time: float | None, now: float, cap: float, rate: float) -> tuple[float, float]:
       if last_time is None:
           return cap, now
       elapsed = now - last_time
       new_tokens = min(cap, tokens + elapsed * rate)
       return new_tokens, now
   ```
   Actually, I need to update the stored state. I'll make a method that updates state in place, or just handle it inline.

   Let's handle `allow`:
   ```python
   def allow(self, key: str, cost: float = 1) -> bool:
       if cost <= 0 or cost > self.capacity:
           raise ValueError("cost must be > 0 and <= capacity")
       if self.has_global and cost > self.global_capacity:
           raise ValueError("cost must be <= global_capacity")

       now = self.clock()

       # Update key bucket
       if key not in self._buckets:
           self._buckets[key] = {"last_time": now, "tokens": self.capacity}
       else:
           bucket = self._buckets[key]
           elapsed = now - bucket["last_time"]
           bucket["tokens"] = min(self.capacity, bucket["tokens"] + elapsed * self.rate)
           bucket["last_time"] = now

       # Update global bucket
       if self.has_global:
           if self._global_last_time is None:
               self._global_last_time = now
               self._global_tokens = self.global_capacity
           else:
               elapsed = now - self._global_last_time
               self._global_tokens = min(self.global_capacity, self._global_tokens + elapsed * self.global_rate)
               self._global_last_time = now

       # Check and consume
       if self._buckets[key]["tokens"] >= cost and self._global_tokens >= cost:
           self._buckets[key]["tokens"] -= cost
           self._global_tokens -= cost
           return True
       return False
   ```

   Wait, `wait_time` should not modify state. It calculates based on current state and `now`.
   ```python
   def wait_time(self, key: str, cost: float = 1) -> float:
       if cost <= 0 or cost > self.capacity:
           raise ValueError("cost must be > 0 and <= capacity")
       if self.has_global and cost > self.global_capacity:
           raise ValueError("cost must be <= global_capacity")

       now = self.clock()

       # Calculate current key tokens without modifying state
       if key not in self._buckets:
           key_tokens = self.capacity
       else:
           bucket = self._buckets[key]
           elapsed = now - bucket["last_time"]
           key_tokens = min(self.capacity, bucket["tokens"] + elapsed * self.rate)

       # Calculate current global tokens without modifying state
       if self.has_global:
           if self._global_last_time is None:
               global_tokens = self.global_capacity
           else:
               elapsed = now - self._global_last_time
               global_tokens = min(self.global_capacity, self._global_tokens + elapsed * self.global_rate)
       else:
           global_tokens = float('inf') # No global constraint

       if key_tokens >= cost and global_tokens >= cost:
           return 0.0

       # Time needed for key
       if key_tokens >= cost:
           time_key = 0.0
       else:
           time_key = (cost - key_tokens) / self.rate

       # Time needed for global
       if self.has_global:
           if global_tokens >= cost:
               time_global = 0.0
           else:
               time_global = (cost - global_tokens) / self.global_rate
       else:
           time_global = 0.0

       return max(time_key, time_global)
   ```

   `tokens` method:
   ```python
   def tokens(self, key: str) -> float:
       now = self.clock()
       if key not in self._buckets:
           return self.capacity
       bucket = self._buckets[key]
       elapsed = now - bucket["last_time"]
       return min(self.capacity, bucket["tokens"] + elapsed * self.rate)
   ```

   Wait, should `tokens` update the bucket's `last_time`? The problem says "tokens the key's bucket holds now". It doesn't say it modifies state. Usually, query methods don't modify state. I'll leave it as read-only. But if I don't update `last_time`, subsequent `allow` calls will calculate elapsed time from the old `last_time`, which is correct because no time passed in reality. So it's fine.

   Let's double check constraints and edge cases:
   - `capacity` and `rate` must both be > 0. Checked.
   - `global_capacity` and `global_rate` must be both None or both > 0. Checked.
   - `allow` and `wait_time` raise ValueError if cost <= 0, or cost > capacity, or (with global) cost > global_capacity. Checked.
   - Buckets start at capacity/global_capacity. Checked.
   - Refill continuously at rate, never above capacity. Checked.
   - `allow` takes cost from each if possible, else takes nothing. Checked.
   - `wait_time` returns seconds from now. Checked.
   - `tokens` returns current tokens. Checked.
   - Tolerance 1e-9: standard float arithmetic is fine. I'll avoid unnecessary precision issues.

   One detail: `wait_time` says "if nothing else happened meanwhile". This implies we calculate based on current state and `now`. My implementation does exactly that.

   Another detail: `global_capacity` and `global_rate` validation order. The problem says: "global_capacity and global_rate must be both None (no global bucket) or both > 0, else ValueError."
   I'll implement it carefully:
   ```python
   if (global_capacity is None) != (global_rate is None):
       raise ValueError("global_capacity and global_rate must be both None or both > 0")
   if global_capacity is not None and (global_capacity <= 0 or global_rate <= 0):
       raise ValueError("global_capacity and global_rate must be both None or both > 0")
   ```
   This covers it.

   What about `cost > capacity` check in `allow` and `wait_time`? The problem says: "allow and wait_time raise ValueError if cost <= 0, or cost > capacity, or (with a global bucket) cost > global_capacity."
   I'll raise `ValueError` with a clear message, or just `raise ValueError(...)`. The exact message doesn't matter usually, but I'll keep it simple.

   Let's refine the code structure:

   ```python
   class RateLimiter:
       def __init__(self, capacity: float, rate: float, clock, global_capacity: float | None = None, global_rate: float | None = None):
           if capacity <= 0 or rate <= 0:
               raise ValueError("capacity and rate must be > 0")
           if (global_capacity is None) != (global_rate is None):
               raise ValueError("global_capacity and global_rate must be both None or both > 0")
           if global_capacity is not None and (global_capacity <= 0 or global_rate <= 0):
               raise ValueError("global_capacity and global_rate must be > 0")

           self.capacity = capacity
           self.rate = rate
           self.clock = clock
           self.has_global = global_capacity is not None
           self.global_capacity = global_capacity if global_capacity is not None else 0.0
           self.global_rate = global_rate if global_rate is not None else 0.0

           self._buckets = {}
           self._global_last_time = None
           self._global_tokens = self.global_capacity

       def _get_key_tokens(self, key: str, now: float) -> float:
           if key not in self._buckets:
               return self.capacity
           bucket = self._buckets[key]
           elapsed = now - bucket["last_time"]
           return min(self.capacity, bucket["tokens"] + elapsed * self.rate)

       def _get_global_tokens(self, now: float) -> float:
           if not self.has_global:
               return float('inf')
           if self._global_last_time is None:
               return self.global_capacity
           elapsed = now - self._global_last_time
           return min(self.global_capacity, self._global_tokens + elapsed * self.global_rate)

       def _update_key(self, key: str, now: float):
           if key not in self._buckets:
               self._buckets[key] = {"last_time": now, "tokens": self.capacity}
           else:
               bucket = self._buckets[key]
               elapsed = now - bucket["last_time"]
               bucket["tokens"] = min(self.capacity, bucket["tokens"] + elapsed * self.rate)
               bucket["last_time"] = now

       def _update_global(self, now: float):
           if self._global_last_time is None:
               self._global_last_time = now
               self._global_tokens = self.global_capacity
           else:
               elapsed = now - self._global_last_time
               self._global_tokens = min(self.global_capacity, self._global_tokens + elapsed * self.global_rate)
               self._global_last_time = now

       def allow(self, key: str, cost: float = 1) -> bool:
           if cost <= 0 or cost > self.capacity:
               raise ValueError("cost must be > 0 and <= capacity")
           if self.has_global and cost > self.global_capacity:
               raise ValueError("cost must be <= global_capacity")

           now = self.clock()
           self._update_key(key, now)
           if self.has_global:
               self._update_global(now)

           if self._buckets[key]["tokens"] >= cost and self._global_tokens >= cost:
               self._buckets[key]["tokens"] -= cost
               self._global_tokens -= cost
               return True
           return False

       def wait_time(self, key: str, cost: float = 1) -> float:
           if cost <= 0 or cost > self.capacity:
               raise ValueError("cost must be > 0 and <= capacity")
           if self.has_global and cost > self.global_capacity:
               raise ValueError("cost must be <= global_capacity")

           now = self.clock()
           key_tokens = self._get_key_tokens(key, now)
           global_tokens = self._get_global_tokens(now)

           if key_tokens >= cost and global_tokens >= cost:
               return 0.0

           time_key = 0.0 if key_tokens >= cost else (cost - key_tokens) / self.rate
           time_global = 0.0 if global_tokens >= cost else (cost - global_tokens) / self.global_rate

           return max(time_key, time_global)

       def tokens(self, key: str) -> float:
           now = self.clock()
           return self._get_key_tokens(key, now)
   ```

   Wait, `wait_time` says "if nothing else happened meanwhile". This implies we calculate based on current state. My implementation does that. But should `wait_time` update the bucket's `last_time`? No, it's a query. If I don't update `last_time`, subsequent calls will correctly calculate from the original `last_time`. That's correct.

   One subtle point: `global_tokens` in `wait_time` returns `float('inf')` if no global bucket. That's fine for comparison `global_tokens >= cost`.

   Check `tokens` method: "the tokens the key's bucket holds now (capacity for a key never used)." My `_get_key_tokens` handles this.

   Check `allow` method: "if the key's bucket holds at least cost tokens and so does the global bucket (if any), take cost from each and return True. Otherwise take nothing from either bucket and return False."
   My implementation updates both buckets first (refill), then checks, then consumes. This matches "holds at least cost tokens" after refill. The problem says "holds at least cost tokens", which implies current state after refill. Yes.

   What about `wait_time` raising ValueError? The problem says "allow and wait_time raise ValueError if cost <= 0, or cost > capacity, or (with a global bucket) cost > global_capacity." I've added these checks.

   One thing: `global_capacity` and `global_rate` validation. The problem says "global_capacity and global_rate must be both None (no global bucket) or both > 0, else ValueError."
   My code:
   ```python
   if (global_capacity is None) != (global_rate is None):
       raise ValueError("...")
   if global_capacity is not None and (global_capacity <= 0 or global_rate <= 0):
       raise ValueError("...")
   ```
   This is correct.

   Let's consider precision. The problem says "Results are compared with a tolerance of 1e-9." This is for the test harness. I don't need to do anything special, just use standard float arithmetic.

   One potential issue: `wait_time` might be called before any `allow`, and `clock()` returns some time `t0`. My `_get_key_tokens` returns `capacity` if key not in buckets. That's correct.
   What if `wait_time` is called, then `allow` is called later? The `last_time` for the key is still `None`, so `allow` will set it to `clock()` and start at `capacity`. This is correct because no time passed in reality between calls (or rather, `clock()` handles it).

   Wait, should `wait_time` update the bucket's `last_time` to `now`? The problem says "takes no tokens". It doesn't explicitly say it doesn't update time, but typically query methods shouldn't mutate state. If I don't update `last_time`, subsequent `allow` calls will calculate `elapsed = now - old_last_time`, which is correct because `clock()` returns the actual current time. So it's fine.

   Let's test mentally with the example:
   capacity=3, rate=1, clock at 0.
   `allow("a")` -> now=0. key not in buckets -> sets last_time=0, tokens=3. global none. tokens>=1 -> consumes 1, returns True. tokens=2.
   `allow("a")` -> now=0. elapsed=0. tokens=2. consumes 1. tokens=1.
   `allow("a")` -> now=0. elapsed=0. tokens=1. consumes 1. tokens=0.
   `allow("a")` -> now=0. elapsed=0. tokens=0. 0 < 1 -> returns False.
   `wait_time("a")` -> now=0. key_tokens=0. global_tokens=inf. key_tokens < 1. time_key = (1-0)/1 = 1.0. returns 1.0. Correct.
   `tokens("a")` at time 0.5 -> now=0.5. elapsed=0.5. tokens = min(3, 0 + 0.5*1) = 0.5. Correct.

   What about global bucket?
   capacity=3, rate=1, global_capacity=2, global_rate=0.5.
   `allow("a")` at t=0: key tokens=3, global tokens=2. consumes 1 each. key=2, global=1.
   `allow("a")` at t=0: key tokens=2, global tokens=1. consumes 1 each. key=1, global=0.
   `allow("a")` at t=0: key tokens=1, global tokens=0. global < 1 -> returns False.
   `wait_time("a")` at t=0: key_tokens=1, global_tokens=0.
   time_key = (1-1)/1 = 0.
   time_global = (1-0)/0.5 = 2.0.
   returns 2.0. Correct.

   One detail: `wait_time` says "if nothing else happened meanwhile". This implies we calculate based on current state. My implementation does exactly that.

   Another detail: `tokens` method. Should it update `last_time`? The problem doesn't say. I'll leave it as read-only. If tests expect `tokens` to update state, it might cause issues, but typically `tokens` is a query. I'll stick with read-only. Actually, to be safe, I could update `last_time` in `tokens`, but it's not necessary. I'll keep it read-only.

   Wait, the problem says "Buckets: every key has its own bucket; it holds capacity tokens (full) when the key is first used; tokens refill continuously at rate tokens per second, never above capacity". This implies the refill happens over time. My `_get_key_tokens` calculates it correctly.

   One thing: `wait_time` might be called when `key` is not in `_buckets`. My code handles it: returns `capacity`. Correct.

   Let's check `ValueError` conditions again:
   "allow and wait_time raise ValueError if cost <= 0, or cost > capacity, or (with a global bucket) cost > global_capacity."
   I'll raise `ValueError` with a message. The exact message doesn't matter.

   Code structure looks solid. I'll put it in a single block.

   One minor improvement: `global_tokens` in `wait_time` returns `float('inf')`. That's fine.
   I should make sure `self.global_capacity` and `self.global_rate` are stored correctly even if `None` is passed. I used `self.global_capacity = global_capacity if global_capacity is not None else 0.0`. That's fine.

   Let's verify the `__init__` validation order:
   ```python
   if capacity <= 0 or rate <= 0:
       raise ValueError("capacity and rate must be > 0")
   if (global_capacity is None) != (global_rate is None):
       raise ValueError("global_capacity and global_rate must be both None or both > 0")
   if global_capacity is not None and (global_capacity <= 0 or global_rate <= 0):
       raise ValueError("global_capacity and global_rate must be > 0")
   ```
   This covers all cases.

   One thing: `wait_time` and `allow` check `cost > self.capacity` and `cost > self.global_capacity`. What if `cost` is exactly `capacity`? It should be allowed. `cost > capacity` raises error. So `cost == capacity` is fine. My check `cost > self.capacity` is correct.

   Should I use `math.isclose` anywhere? The problem says "Results are compared with a tolerance of 1e-9." This is for the test framework, not for my implementation. I'll stick to standard float comparisons.

   Final check of the code:
   ```python
   class RateLimiter:
       def __init__(self, capacity: float, rate: float, clock, global_capacity: float | None = None, global_rate: float | None = None):
           if capacity <= 0 or rate <= 0:
               raise ValueError("capacity and rate must be > 0")
           if (global_capacity is None) != (global_rate is None):
               raise ValueError("global_capacity and global_rate must be both None or both > 0")
           if global_capacity is not None and (global_capacity <= 0 or global_rate <= 0):
               raise ValueError("global_capacity and global_rate must be > 0")

           self.capacity = capacity
           self.rate = rate
           self.clock = clock
           self.has_global = global_capacity is not None
           self.global_capacity = global_capacity if global_capacity is not None else 0.0
           self.global_rate = global_rate if global_rate is not None else 0.0

           self._buckets = {}
           self._global_last_time = None
           self._global_tokens = self.global_capacity

       def _get_key_tokens(self, key: str, now: float) -> float:
           if key not in self._buckets:
               return self.capacity
           bucket = self._buckets[key]
           elapsed = now - bucket["last_time"]
           return min(self.capacity, bucket["tokens"] + elapsed * self.rate)

       def _get_global_tokens(self, now: float) -> float:
           if not self.has_global:
               return float('inf')
           if self._global_last_time is None:
               return self.global_capacity
           elapsed = now - self._global_last_time
           return min(self.global_capacity, self._global_tokens + elapsed * self.global_rate)

       def _update_key(self, key: str, now: float):
           if key not in self._buckets:
               self._buckets[key] = {"last_time": now, "tokens": self.capacity}
           else:
               bucket = self._buckets[key]
               elapsed = now - bucket["last_time"]
               bucket["tokens"] = min(self.capacity, bucket["tokens"] + elapsed * self.rate)
               bucket["last_time"] = now

       def _update_global(self, now: float):
           if self._global_last_time is None:
               self._global_last_time = now
               self._global_tokens = self.global_capacity
           else:
               elapsed = now - self._global_last_time
               self._global_tokens = min(self.global_capacity, self._global_tokens + elapsed * self.global_rate)
               self._global_last_time = now

       def allow(self, key: str, cost: float = 1) -> bool:
           if cost <= 0 or cost > self.capacity:
               raise ValueError("cost must be > 0 and <= capacity")
           if self.has_global and cost > self.global_capacity:
               raise ValueError("cost must be <= global_capacity")

           now = self.clock()
           self._update_key(key, now)
           if self.has_global:
               self._update_global(now)

           if self._buckets[key]["tokens"] >= cost and self._global_tokens >= cost:
               self._buckets[key]["tokens"] -= cost
               self._global_tokens -= cost
               return True
           return False

       def wait_time(self, key: str, cost: float = 1) -> float:
           if cost <= 0 or cost > self.capacity:
               raise ValueError("cost must be > 0 and <= capacity")
           if self.has_global and cost > self.global_capacity:
               raise ValueError("cost must be <= global_capacity")

           now = self.clock()
           key_tokens = self._get_key_tokens(key, now)
           global_tokens = self._get_global_tokens(now)

           if key_tokens >= cost and global_tokens >= cost:
               return 0.0

           time_key = 0.0 if key_tokens >= cost else (cost - key_tokens) / self.rate
           time_global = 0.0 if global_tokens >= cost else (cost - global_tokens) / self.global_rate

           return max(time_key, time_global)

       def tokens(self, key: str) -> float:
           now = self.clock()
           return self._get_key_tokens(key, now)
   ```

   Wait, `wait_time` says "if nothing else happened meanwhile". This implies we calculate based on current state. My implementation does that.
   One thing: `wait_time` might be called when `key` is not in `_buckets`. `_get_key_tokens` returns `capacity`. That's correct.
   What about `tokens`? It returns current tokens. Correct.
   The problem says "Buckets: every key has its own bucket; it holds capacity tokens (full) when the key is first used". My code initializes to `capacity` on first access. Correct.
   "tokens refill continuously at rate tokens per second, never above capacity". My code does `min(cap, tokens + elapsed * rate)`. Correct.
   "global bucket ... holds global_capacity tokens at creation and refills the same way". My code initializes to `global_capacity` on first access. Correct.

   One minor point: `wait_time` and `allow` check `cost > self.capacity`. Should it be `cost > self.capacity` or `cost > self.capacity`? The problem says "cost > capacity". So `cost > self.capacity` is correct.
   Also, `cost <= 0` check is correct.

   I think this is solid. I'll output it.
   One thing: `global_capacity` and `global_rate` validation. The problem says "global_capacity and global_rate must be both None (no global bucket) or both > 0, else ValueError."
   My code:
   ```python
   if (global_capacity is None) != (global_rate is None):
       raise ValueError("global_capacity and global_rate must be both None or both > 0")
   if global_capacity is not None and (global_capacity <= 0 or global_rate <= 0):
       raise ValueError("global_capacity and global_rate must be > 0")
   ```
   This is correct.

   I'll wrap it in a single code block as requested.
   No extra text, just the code.
   Ready. 
   Self-Correction/Refinement during thought:
   Should `wait_time` update the bucket's `last_time`? The problem says "takes no tokens". It doesn't explicitly forbid updating time, but typically query methods shouldn't mutate state. If I don't update `last_time`, subsequent calls will correctly calculate from the original `last_time`. This is fine.
   What about `tokens`? Same.
   I'll keep them read-only.

   One detail: `wait_time` says "if nothing else happened meanwhile". This is just clarifying that it's a theoretical calculation based on current state. My implementation matches this.

   All good.
   Output matches the draft.
   I will produce the final answer. 
   One minor thing: `float('inf')` is fine, but I could just use a large number or handle it explicitly. `float('inf')` is standard and works with `>=` comparisons. It's fine.
   I'll stick with it.
   Final code looks good.✅
   Output generation. 
   [Done] 
   *Self-Correction/Verification during generation prep*:
   Wait, `wait_time` might be called before any `allow`, and `clock()` returns `t0`. `_get_key_tokens` returns `capacity`. Correct.
   What if `cost` is exactly `capacity`? `cost > self.capacity` is False, so it passes. Correct.
   What if `global_capacity` is `None`? `self.has_global` is False, so `global_tokens` returns `inf`. `global_tokens >= cost` is True. Correct.
   All edge cases covered.
   The code is ready.