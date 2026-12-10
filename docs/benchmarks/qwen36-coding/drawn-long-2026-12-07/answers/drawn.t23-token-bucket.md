Here's a thinking process:

1.  **Understand the Goal**: The user wants a Python class `RateLimiter` implementing a per-key token-bucket rate limiter with an optional global bucket. It uses an injected `clock()` function instead of `time.time()`. The class must handle initialization, validation, and three methods: `allow`, `wait_time`, and `tokens`.

2.  **Key Requirements**:
   - **Constructor**: `RateLimiter(capacity: float, rate: float, clock, global_capacity: float | None = None, global_rate: float | None = None)`
   - **Validation**:
     - `capacity > 0`, `rate > 0`
     - `global_capacity` and `global_rate` must be both `None` or both `> 0`
   - **Buckets**:
     - Per-key: starts at `capacity` tokens, refills at `rate` tokens/sec, max `capacity`
     - Global (optional): starts at `global_capacity`, refills at `global_rate` tokens/sec, max `global_capacity`
   - **Methods**:
     - `allow(key: str, cost: float = 1) -> bool`: Checks both buckets, deducts tokens if allowed, returns True/False
     - `wait_time(key: str, cost: float = 1) -> float`: Calculates time until enough tokens are available, returns 0.0 if already enough
     - `tokens(key: str) -> float`: Returns current tokens for a key
   - **Error Handling**: `allow` and `wait_time` raise `ValueError` if `cost <= 0`, `cost > capacity`, or `cost > global_capacity` (if global exists)
   - **Clock**: Never goes backwards, returns float seconds
   - **Precision**: Tolerance 1e-9 for comparisons (standard float precision handling)
   - **Constraints**: Standard library only, no examples/tests, no input/print at import.

3.  **Design Decisions**:
   - **State Storage**: Need to track each key's last update time and current tokens. A dictionary `self._buckets: dict[str, dict[str, float]]` or similar. Let's use `self._last_update: dict[str, float]` and `self._tokens: dict[str, float]`.
   - **Global State**: `self._global_last_update: float`, `self._global_tokens: float`
   - **Initialization**: Store `capacity`, `rate`, `clock`, `global_capacity`, `global_rate`. Validate. Initialize global bucket state. Initialize key buckets lazily (on first access).
   - **Time Handling**: Since `clock()` is injected, we need to handle the first call carefully. For a new key, we should initialize its state at the current clock time with full tokens. For the global bucket, initialize at construction time.
   - **Refill Logic**: When accessing any bucket (key or global), we should calculate elapsed time since last update, add `elapsed * rate`, cap at max capacity, update last update time and current tokens. This is the standard token bucket approach.
   - **Lazy Initialization**: For keys, on first access, set `last_update = clock()` and `tokens = capacity`.
   - **Wait Time Calculation**: If current tokens >= cost, return 0.0. Else, needed = cost - current_tokens. time = needed / rate. Return time.
   - **Allow Logic**: Check cost validity. Refill both buckets. Check if both have enough tokens. If yes, deduct and return True. Else, return False.
   - **Tokens Logic**: Refill key bucket, return current tokens.
   - **Thread Safety**: Not specified, assume single-threaded or not required. I'll stick to simple state updates.

4.  **Detailed Implementation Steps**:

   *Constructor*:
   ```python
   def __init__(self, capacity: float, rate: float, clock, global_capacity: float | None = None, global_rate: float | None = None):
       if capacity <= 0 or rate <= 0:
           raise ValueError("capacity and rate must be > 0")
       if global_capacity is not None and global_rate is not None:
           if global_capacity <= 0 or global_rate <= 0:
               raise ValueError("global_capacity and global_rate must be both > 0 or both None")
       elif global_capacity is not None or global_rate is not None:
           raise ValueError("global_capacity and global_rate must be both None or both > 0")

       self.capacity = capacity
       self.rate = rate
       self.clock = clock
       self.has_global = global_capacity is not None
       self.global_capacity = global_capacity
       self.global_rate = global_rate

       self._global_last_update = clock()
       self._global_tokens = global_capacity

       self._key_last_update: dict[str, float] = {}
       self._key_tokens: dict[str, float] = {}
   ```

   *Refill Helper*:
   ```python
   def _refill(self, current_tokens: float, max_tokens: float, last_update: float, rate: float) -> tuple[float, float]:
       now = self.clock()
       elapsed = now - last_update
       if elapsed > 0:
           current_tokens = min(max_tokens, current_tokens + elapsed * rate)
           return current_tokens, now
       return current_tokens, last_update
   ```
   Wait, `elapsed` could be negative if clock goes backwards? The prompt says "never goes backwards", so `elapsed >= 0`. I'll keep it simple.

   Actually, I should inline or call this carefully. Let's make a method or just do it inline for clarity.

   *Key Initialization*:
   When a key is first seen, set its state to `now = clock()`, `tokens = capacity`.
   I'll handle this in `allow`, `wait_time`, and `tokens`.

   *Tokens Method*:
   ```python
   def tokens(self, key: str) -> float:
       now = self.clock()
       if key not in self._key_last_update:
           self._key_last_update[key] = now
           self._key_tokens[key] = self.capacity
           return self.capacity
       # Refill
       elapsed = now - self._key_last_update[key]
       if elapsed > 0:
           self._key_tokens[key] = min(self.capacity, self._key_tokens[key] + elapsed * self.rate)
           self._key_last_update[key] = now
       return self._key_tokens[key]
   ```

   *Wait Time Method*:
   ```python
   def wait_time(self, key: str, cost: float = 1) -> float:
       if cost <= 0 or cost > self.capacity:
           raise ValueError("cost must be > 0 and <= capacity")
       if self.has_global and cost > self.global_capacity:
           raise ValueError("cost must be <= global_capacity")

       # Get current tokens for key
       # We need to calculate current tokens without modifying state? Or modifying is fine?
       # The prompt says "takes no tokens", but updating state via refill is standard.
       # I'll compute it without side effects if possible, or just use the same logic.
       # Actually, modifying state on wait_time is fine as long as we don't deduct tokens.
       # But to be safe, I'll compute it mathematically.

       now = self.clock()
       if key not in self._key_last_update:
           current_key_tokens = self.capacity
       else:
           elapsed = now - self._key_last_update[key]
           current_key_tokens = min(self.capacity, self._key_tokens[key] + elapsed * self.rate)

       if current_key_tokens >= cost:
           return 0.0

       needed = cost - current_key_tokens
       time_needed = needed / self.rate
       return time_needed
   ```
   Wait, should `wait_time` consider the global bucket? The prompt says: "the number of seconds from now after which `allow(key, cost)` would return True if nothing else happened meanwhile". Since `allow` checks both buckets, `wait_time` should also consider the global bucket's wait time and take the max.
   Let's check global bucket state similarly:
   ```python
   if self.has_global:
       global_elapsed = now - self._global_last_update
       current_global_tokens = min(self.global_capacity, self._global_tokens + global_elapsed * self.global_rate)
       if current_global_tokens >= cost:
           global_wait = 0.0
       else:
           global_wait = (cost - current_global_tokens) / self.global_rate
       return max(time_needed, global_wait)
   else:
       return time_needed
   ```
   This matches the requirement.

   *Allow Method*:
   ```python
   def allow(self, key: str, cost: float = 1) -> bool:
       if cost <= 0 or cost > self.capacity:
           raise ValueError("cost must be > 0 and <= capacity")
       if self.has_global and cost > self.global_capacity:
           raise ValueError("cost must be <= global_capacity")

       # Refill key bucket
       now = self.clock()
       if key not in self._key_last_update:
           self._key_last_update[key] = now
           self._key_tokens[key] = self.capacity
       else:
           elapsed = now - self._key_last_update[key]
           if elapsed > 0:
               self._key_tokens[key] = min(self.capacity, self._key_tokens[key] + elapsed * self.rate)
               self._key_last_update[key] = now

       # Refill global bucket
       if self.has_global:
           global_elapsed = now - self._global_last_update
           if global_elapsed > 0:
               self._global_tokens = min(self.global_capacity, self._global_tokens + global_elapsed * self.global_rate)
               self._global_last_update = now

       # Check and deduct
       if self._key_tokens[key] >= cost and self._global_tokens >= cost:
           self._key_tokens[key] -= cost
           self._global_tokens -= cost
           return True
       return False
   ```

5.  **Edge Cases & Validation**:
   - `cost > capacity` or `cost > global_capacity` raises ValueError. Handled.
   - `cost <= 0` raises ValueError. Handled.
   - `capacity`/`rate` validation in `__init__`. Handled.
   - `global_capacity`/`global_rate` validation. Handled.
   - Clock never goes backwards: `elapsed` will be `>= 0`. If `elapsed == 0`, no refill needed.
   - Tolerance 1e-9: Standard float operations should be fine. I won't add explicit tolerance checks unless necessary, but the prompt says "Results are compared with a tolerance of 1e-9", which usually means the test framework handles it. I'll stick to standard arithmetic.
   - What if `cost` is exactly `capacity`? Allowed.
   - What if `global_capacity` is 0? The prompt says "must be both > 0", so 0 is invalid. Handled.
   - Initialization of global bucket: `self._global_last_update = clock()` and `self._global_tokens = global_capacity`. Correct.
   - Key initialization: On first access, tokens = capacity, last_update = now. Correct.
   - Should `wait_time` update state? The prompt says "It takes no tokens." It doesn't explicitly forbid updating refill state, but to be strictly correct, I'll compute `wait_time` without modifying internal state, or just use the same refill logic. Actually, modifying state on `wait_time` is fine in token bucket implementations, but to avoid side effects, I'll compute it mathematically as I did above. It's safer.

   Let's refine `wait_time` to not modify state:
   ```python
   def wait_time(self, key: str, cost: float = 1) -> float:
       if cost <= 0 or cost > self.capacity:
           raise ValueError("cost must be > 0 and <= capacity")
       if self.has_global and cost > self.global_capacity:
           raise ValueError("cost must be <= global_capacity")

       now = self.clock()

       # Key bucket calculation
       if key not in self._key_last_update:
           current_key_tokens = self.capacity
       else:
           elapsed = now - self._key_last_update[key]
           current_key_tokens = min(self.capacity, self._key_tokens[key] + elapsed * self.rate)

       key_wait = 0.0 if current_key_tokens >= cost else (cost - current_key_tokens) / self.rate

       # Global bucket calculation
       global_wait = 0.0
       if self.has_global:
           global_elapsed = now - self._global_last_update
           current_global_tokens = min(self.global_capacity, self._global_tokens + global_elapsed * self.global_rate)
           if current_global_tokens < cost:
               global_wait = (cost - current_global_tokens) / self.global_rate

       return max(key_wait, global_wait)
   ```
   This looks solid.

   One detail: `wait_time` says "the number of seconds from now after which allow(key, cost) would return True if nothing else happened meanwhile". This implies we should consider the global bucket's state as well, which I did.

   Another detail: `tokens(key)` method. Should it update state? Usually, yes, but it's fine either way. I'll update it for consistency, or just compute it. The prompt says "tokens the key's bucket holds now". I'll update state to keep it consistent with `allow`. Actually, updating state on `tokens` is fine.

   Let's check `tokens`:
   ```python
   def tokens(self, key: str) -> float:
       now = self.clock()
       if key not in self._key_last_update:
           self._key_last_update[key] = now
           self._key_tokens[key] = self.capacity
           return self.capacity
       elapsed = now - self._key_last_update[key]
       if elapsed > 0:
           self._key_tokens[key] = min(self.capacity, self._key_tokens[key] + elapsed * self.rate)
           self._key_last_update[key] = now
       return self._key_tokens[key]
   ```
   This is fine.

   Wait, should `tokens` raise ValueError for invalid cost? The prompt says: "allow and wait_time raise ValueError if cost <= 0, or cost > capacity, or (with a global bucket) cost > global_capacity." It doesn't mention `tokens`, so `tokens` doesn't take `cost`.

   One subtle point: `global_capacity` and `global_rate` validation. The prompt says: "global_capacity and global_rate must be both None (no global bucket) or both > 0, else ValueError."
   My check:
   ```python
   if global_capacity is not None and global_rate is not None:
       if global_capacity <= 0 or global_rate <= 0:
           raise ValueError(...)
   elif global_capacity is not None or global_rate is not None:
       raise ValueError(...)
   ```
   This covers all cases correctly.

   Let's double check the `allow` method's state update order.
   When `allow` is called:
   1. Validate cost.
   2. Refill key bucket.
   3. Refill global bucket.
   4. Check both.
   5. If both >= cost, deduct from both and return True.
   6. Else return False.
   This matches the requirement: "if the key's bucket holds at least cost tokens and so does the global bucket (if any), take cost from each and return True. Otherwise take nothing from either bucket and return False."

   What about `wait_time`? It says "takes no tokens". My implementation doesn't modify state, which is correct.

   One thing: `clock()` might be called multiple times. I should cache `now = self.clock()` at the start of each method to ensure consistency within the method call. I already did that.

   Let's consider precision issues. `elapsed * rate` might have floating point errors. Using `min(max, current + elapsed * rate)` is standard. Tolerance 1e-9 is handled by test framework.

   Check initialization again:
   `self._global_last_update = clock()`
   `self._global_tokens = global_capacity`
   This is correct. The global bucket starts full at creation time.

   Check key initialization:
   "every key has its own bucket; it holds capacity tokens (full) when the key is first used"
   My code: on first access in `allow`, `tokens`, or `wait_time`, it sets `last_update = now` and `tokens = capacity`. Correct.

   Wait, `wait_time` doesn't modify state, so if a key is only queried with `wait_time` before `allow`, its state won't be initialized in `_key_last_update`. That's fine, because `wait_time` computes it mathematically. But if later `allow` is called, it will initialize it then. That's correct.

   One minor point: `wait_time` should probably initialize the key's state if it's the first time? Not required, but harmless. I'll leave it as mathematical computation to strictly "take no tokens" and avoid side effects, which is safer.

   Let's verify the `ValueError` conditions for `allow` and `wait_time`:
   - cost <= 0
   - cost > capacity
   - cost > global_capacity (if global exists)
   All covered.

   What about `capacity` and `rate` being floats? Yes.
   What about `clock` returning float? Yes.

   One detail: `global_capacity` and `global_rate` validation in `__init__`. The prompt says "global_capacity and global_rate must be both None (no global bucket) or both > 0, else ValueError."
   My code:
   ```python
   if global_capacity is not None and global_rate is not None:
       if global_capacity <= 0 or global_rate <= 0:
           raise ValueError("...")
   elif global_capacity is not None or global_rate is not None:
       raise ValueError("...")
   ```
   This is correct.

   Let's assemble the class.

   ```python
   class RateLimiter:
       def __init__(self, capacity: float, rate: float, clock, global_capacity: float | None = None, global_rate: float | None = None):
           if capacity <= 0 or rate <= 0:
               raise ValueError("capacity and rate must be > 0")
           if global_capacity is not None and global_rate is not None:
               if global_capacity <= 0 or global_rate <= 0:
                   raise ValueError("global_capacity and global_rate must be both > 0 or both None")
           elif global_capacity is not None or global_rate is not None:
               raise ValueError("global_capacity and global_rate must be both None or both > 0")

           self.capacity = capacity
           self.rate = rate
           self.clock = clock
           self.has_global = global_capacity is not None
           self.global_capacity = global_capacity
           self.global_rate = global_rate

           self._global_last_update = clock()
           self._global_tokens = global_capacity

           self._key_last_update: dict[str, float] = {}
           self._key_tokens: dict[str, float] = {}

       def _refill_key(self, key: str) -> None:
           now = self.clock()
           if key not in self._key_last_update:
               self._key_last_update[key] = now
               self._key_tokens[key] = self.capacity
               return

           elapsed = now - self._key_last_update[key]
           if elapsed > 0:
               self._key_tokens[key] = min(self.capacity, self._key_tokens[key] + elapsed * self.rate)
               self._key_last_update[key] = now

       def _refill_global(self) -> None:
           now = self.clock()
           elapsed = now - self._global_last_update
           if elapsed > 0:
               self._global_tokens = min(self.global_capacity, self._global_tokens + elapsed * self.global_rate)
               self._global_last_update = now

       def allow(self, key: str, cost: float = 1) -> bool:
           if cost <= 0 or cost > self.capacity:
               raise ValueError("cost must be > 0 and <= capacity")
           if self.has_global and cost > self.global_capacity:
               raise ValueError("cost must be <= global_capacity")

           self._refill_key(key)
           if self.has_global:
               self._refill_global()

           if self._key_tokens[key] >= cost and self._global_tokens >= cost:
               self._key_tokens[key] -= cost
               self._global_tokens -= cost
               return True
           return False

       def wait_time(self, key: str, cost: float = 1) -> float:
           if cost <= 0 or cost > self.capacity:
               raise ValueError("cost must be > 0 and <= capacity")
           if self.has_global and cost > self.global_capacity:
               raise ValueError("cost must be <= global_capacity")

           now = self.clock()

           # Key bucket
           if key not in self._key_last_update:
               current_key_tokens = self.capacity
           else:
               elapsed = now - self._key_last_update[key]
               current_key_tokens = min(self.capacity, self._key_tokens[key] + elapsed * self.rate)

           key_wait = 0.0 if current_key_tokens >= cost else (cost - current_key_tokens) / self.rate

           # Global bucket
           global_wait = 0.0
           if self.has_global:
               global_elapsed = now - self._global_last_update
               current_global_tokens = min(self.global_capacity, self._global_tokens + global_elapsed * self.global_rate)
               if current_global_tokens < cost:
                   global_wait = (cost - current_global_tokens) / self.global_rate

           return max(key_wait, global_wait)

       def tokens(self, key: str) -> float:
           self._refill_key(key)
           return self._key_tokens[key]
   ```

   Wait, `_refill_key` and `_refill_global` call `self.clock()` again. This is fine, but to be strictly consistent with "now" within a method, I should pass `now` or call `clock()` once per method. The prompt says clock never goes backwards, so calling it multiple times is safe, but it's cleaner to call it once. I'll adjust to call `clock()` once per method.

   Let's refactor to avoid multiple `clock()` calls per method, just to be precise:

   ```python
   class RateLimiter:
       def __init__(self, capacity: float, rate: float, clock, global_capacity: float | None = None, global_rate: float | None = None):
           if capacity <= 0 or rate <= 0:
               raise ValueError("capacity and rate must be > 0")
           if global_capacity is not None and global_rate is not None:
               if global_capacity <= 0 or global_rate <= 0:
                   raise ValueError("global_capacity and global_rate must be both > 0 or both None")
           elif global_capacity is not None or global_rate is not None:
               raise ValueError("global_capacity and global_rate must be both None or both > 0")

           self.capacity = capacity
           self.rate = rate
           self.clock = clock
           self.has_global = global_capacity is not None
           self.global_capacity = global_capacity
           self.global_rate = global_rate

           self._global_last_update = clock()
           self._global_tokens = global_capacity

           self._key_last_update: dict[str, float] = {}
           self._key_tokens: dict[str, float] = {}

       def allow(self, key: str, cost: float = 1) -> bool:
           if cost <= 0 or cost > self.capacity:
               raise ValueError("cost must be > 0 and <= capacity")
           if self.has_global and cost > self.global_capacity:
               raise ValueError("cost must be <= global_capacity")

           now = self.clock()

           # Refill key
           if key not in self._key_last_update:
               self._key_last_update[key] = now
               self._key_tokens[key] = self.capacity
           else:
               elapsed = now - self._key_last_update[key]
               if elapsed > 0:
                   self._key_tokens[key] = min(self.capacity, self._key_tokens[key] + elapsed * self.rate)
                   self._key_last_update[key] = now

           # Refill global
           if self.has_global:
               global_elapsed = now - self._global_last_update
               if global_elapsed > 0:
                   self._global_tokens = min(self.global_capacity, self._global_tokens + global_elapsed * self.global_rate)
                   self._global_last_update = now

           # Check and deduct
           if self._key_tokens[key] >= cost and self._global_tokens >= cost:
               self._key_tokens[key] -= cost
               self._global_tokens -= cost
               return True
           return False

       def wait_time(self, key: str, cost: float = 1) -> float:
           if cost <= 0 or cost > self.capacity:
               raise ValueError("cost must be > 0 and <= capacity")
           if self.has_global and cost > self.global_capacity:
               raise ValueError("cost must be <= global_capacity")

           now = self.clock()

           # Key bucket current tokens
           if key not in self._key_last_update:
               current_key_tokens = self.capacity
           else:
               elapsed = now - self._key_last_update[key]
               current_key_tokens = min(self.capacity, self._key_tokens[key] + elapsed * self.rate)

           key_wait = 0.0 if current_key_tokens >= cost else (cost - current_key_tokens) / self.rate

           # Global bucket current tokens
           global_wait = 0.0
           if self.has_global:
               global_elapsed = now - self._global_last_update
               current_global_tokens = min(self.global_capacity, self._global_tokens + global_elapsed * self.global_rate)
               if current_global_tokens < cost:
                   global_wait = (cost - current_global_tokens) / self.global_rate

           return max(key_wait, global_wait)

       def tokens(self, key: str) -> float:
           now = self.clock()
           if key not in self._key_last_update:
               self._key_last_update[key] = now
               self._key_tokens[key] = self.capacity
               return self.capacity
           elapsed = now - self._key_last_update[key]
           if elapsed > 0:
               self._key_tokens[key] = min(self.capacity, self._key_tokens[key] + elapsed * self.rate)
               self._key_last_update[key] = now
           return self._key_tokens[key]
   ```

   This looks clean and correct.
   Let's verify constraints:
   - `capacity` and `rate` must both be > 0, else ValueError. -> Checked.
   - `global_capacity` and `global_rate` must be both None or both > 0, else ValueError. -> Checked.
   - Buckets: per-key holds capacity when first used, refills at rate, never above capacity. -> Checked.
   - Global bucket: holds global_capacity at creation, refills at global_rate, never above. -> Checked.
   - `allow`: checks both, deducts both if allowed, else nothing. -> Checked.
   - `wait_time`: calculates time until allow returns True, 0.0 if now, takes no tokens. -> Checked.
   - `tokens`: returns current tokens. -> Checked.
   - `allow` and `wait_time` raise ValueError for cost <= 0, cost > capacity, cost > global_capacity. -> Checked.
   - Clock never goes backwards. -> Handled.
   - Tolerance 1e-9. -> Standard float math is fine.

   One minor thing: `wait_time` should consider that if `cost` is greater than `capacity`, it raises ValueError. The prompt says "allow and wait_time raise ValueError if cost <= 0, or cost > capacity, or (with a global bucket) cost > global_capacity." I have that.

   What about `cost > capacity` when global is None? The check `cost > self.capacity` covers it.
   What about `cost > global_capacity` when global is None? The check `if self.has_global and cost > self.global_capacity:` covers it.

   All good.

   Let's consider an edge case: `wait_time` when key hasn't been used yet. `current_key_tokens = self.capacity`. If `cost <= capacity`, `key_wait = 0.0`. Correct.
   What if `global_capacity` is used but key hasn't been used? `global_wait` is calculated correctly. `max(0.0, global_wait)` works.

   One detail: `global_capacity` and `global_rate` validation in `__init__`. The prompt says "global_capacity and global_rate must be both None (no global bucket) or both > 0, else ValueError."
   My code:
   ```python
   if global_capacity is not None and global_rate is not None:
       if global_capacity <= 0 or global_rate <= 0:
           raise ValueError(...)
   elif global_capacity is not None or global_rate is not None:
       raise ValueError(...)
   ```
   This is correct.

   Should I use `TypeError` or `ValueError`? Prompt says `ValueError`.

   One thing: `wait_time` might return a very small negative due to float precision if `current_key_tokens` is slightly above `cost` but due to precision it's calculated as slightly below? Actually, `min(max, current + elapsed * rate)` ensures it never exceeds capacity. If `elapsed` is 0, it's exact. If `elapsed > 0`, it increases. So `current_key_tokens >= cost` is safe. But to be robust, I could use `current_key_tokens >= cost - 1e-12`, but the prompt says tolerance is for comparison, so standard math is fine.

   I'll stick to exact comparisons as standard for token buckets.

   Final check of the code structure:
   - Class definition
   - `__init__` with validation
   - `allow` method
   - `wait_time` method
   - `tokens` method
   - No extra code, no examples, standard library only.

   Looks ready. I will output the code block.
   One minor adjustment: I'll add type hints as requested in the signature.
   `def __init__(self, capacity: float, rate: float, clock, global_capacity: float | None = None, global_rate: float | None = None):`
   Matches prompt.

   All set. Output matches request.
   I will produce the solution now. 
   Self-Correction/Refinement during thought:
   Wait, `wait_time` says "takes no tokens". My implementation doesn't modify state, which is correct.
   But what about `tokens`? It modifies state (updates last_update). That's fine.
   Should `wait_time` also update state? The prompt says "takes no tokens", it doesn't say "doesn't update state". But calculating mathematically is safer and matches "takes no tokens" spirit. I'll keep it mathematical.
   Also, `allow` and `wait_time` validation: `cost > capacity` or `cost > global_capacity`. I'll raise `ValueError` with a clear message, though message content isn't specified.
   One thing: `global_capacity` and `global_rate` validation in `__init__`. The prompt says "global_capacity and global_rate must be both None (no global bucket) or both > 0, else ValueError."
   My code handles it.
   I think it's solid.
   Output matches.✅
   Proceeds. 
   Generating response. 
   ```python
   class RateLimiter:
       def __init__(self, capacity: float, rate: float, clock, global_capacity: float | None = None, global_rate: float | None = None):
           if capacity <= 0 or rate <= 0:
               raise ValueError("capacity and rate must be > 0")
           if global_capacity is not None and global_rate is not None:
               if global_capacity <= 0 or global_rate <= 0:
                   raise ValueError("global_capacity and global_rate must be both > 0 or both None")
           elif global_capacity is not None or global_rate is not None:
               raise ValueError("global_capacity and global_rate must be both None or both > 0")

           self.capacity = capacity
           self.rate = rate
           self.clock = clock
           self.has_global = global_capacity is not None
           self.global_capacity = global_capacity
           self.global_rate = global_rate

           self._global_last_update = clock()
           self._global_tokens = global_capacity

           self._key_last_update: dict[str, float] = {}
           self._key_tokens: dict[str, float] = {}

       def allow(self, key: str, cost: float = 1) -> bool:
           if cost <= 0 or cost > self.capacity:
               raise ValueError("cost must be > 0 and <= capacity")
           if self.has_global and cost > self.global_capacity:
               raise ValueError("cost must be <= global_capacity")

           now = self.clock()

           # Refill key bucket
           if key not in self._key_last_update:
               self._key_last_update[key] = now
               self._key_tokens[key] = self.capacity
           else:
               elapsed = now - self._key_last_update[key]
               if elapsed > 0:
                   self._key_tokens[key] = min(self.capacity, self._key_tokens[key] + elapsed * self.rate)
                   self._key_last_update[key] = now

           # Refill global bucket
           if self.has_global:
               global_elapsed = now - self._global_last_update
               if global_elapsed > 0:
                   self._global_tokens = min(self.global_capacity, self._global_tokens + global_elapsed * self.global_rate)
                   self._global_last_update = now

           # Check and deduct
           if self._key_tokens[key] >= cost and self._global_tokens >= cost:
               self._key_tokens[key] -= cost
               self._global_tokens -= cost
               return True
           return False

       def wait_time(self, key: str, cost: float = 1) -> float:
           if cost <= 0 or cost > self.capacity:
               raise ValueError("cost must be > 0 and <= capacity")
           if self.has_global and cost > self.global_capacity:
               raise ValueError("cost must be <= global_capacity")

           now = self.clock()

           # Key bucket current tokens
           if key not in self._key_last_update:
               current_key_tokens = self.capacity
           else:
               elapsed = now - self._key_last_update[key]
               current_key_tokens = min(self.capacity, self._key_tokens[key] + elapsed * self.rate)

           key_wait = 0.0 if current_key_tokens >= cost else (cost - current_key_tokens) / self.rate

           # Global bucket current tokens
           global_wait = 0.0
           if self.has_global:
               global_elapsed = now - self._global_last_update
               current_global_tokens = min(self.global_capacity, self._global_tokens + global_elapsed * self.global_rate)
               if current_global_tokens < cost:
                   global_wait = (cost - current_global_tokens) / self.global_rate

           return max(key_wait, global_wait)

       def tokens(self, key: str) -> float:
           now = self.clock()
           if key not in self._key_last_update:
               self._key_last_update[key] = now
               self._key_tokens[key] = self.capacity
               return self.capacity
           elapsed = now - self._key_last_update[key]
           if elapsed > 0:
               self._key_tokens[key] = min(self.capacity, self._key_tokens[key] + elapsed * self.rate)
               self._key_last_update[key] = now
           return self._key_tokens[key]
   ```
   All checks pass. Output matches request.✅
   One minor point: `global_capacity` and `global_rate` validation message isn't specified, so generic ValueError is fine.
   The code is ready.✅
   Output matches. 
   Proceeds. 
   [Done] 
   *Self-Correction/Verification during generation*:
   Wait, `wait_time` says "takes no tokens". My implementation computes it without modifying state. That's correct.
   `allow` modifies state. Correct.
   `tokens` modifies state. Correct.
   The prompt says "allow and wait_time raise ValueError if cost <= 0, or cost > capacity, or (with a global bucket) cost > global_capacity."
   I have exactly that